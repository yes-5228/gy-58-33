from datetime import date, timedelta

import pytest
from fastapi import HTTPException

from app.data.store import InMemoryStore
from app.models.domain import Booking, Court, Member, TimeSlot
from app.schemas import BookingCreate
from app.services import bookings as bookings_svc
from app.services import courts as courts_svc
from app.services.settlement import calculate_payable


@pytest.fixture
def store():
    s = InMemoryStore()
    s.courts = {
        1: Court(id=1, name="A1", surface="木地板", indoor=True),
    }
    s.members = {
        1: Member(id=1, name="散客", level="普通", discount_rate=1.0, phone=""),
        2: Member(id=2, name="李明", level="银卡", discount_rate=0.9, phone="13800000001"),
        3: Member(id=3, name="王悦", level="金卡", discount_rate=0.8, phone="13800000002"),
        4: Member(id=4, name="陈教练", level="教练", discount_rate=0.7, phone="13800000003"),
    }
    today = date.today().isoformat()
    s.time_slots = {
        1: TimeSlot(id=1, court_id=1, date=today, label="08:00-10:00", price=60.0, status="available"),
        2: TimeSlot(id=2, court_id=1, date=today, label="10:00-12:00", price=60.0, status="available"),
        3: TimeSlot(id=3, court_id=1, date=today, label="19:00-21:00", price=120.0, status="available"),
        4: TimeSlot(id=4, court_id=1, date=today, label="14:00-16:00", price=80.0, status="available"),
        5: TimeSlot(id=5, court_id=1, date=today, label="16:00-18:00", price=80.0, status="available"),
    }
    s.bookings = {}
    s._next_slot_id = 10
    s._next_booking_id = 1
    return s


@pytest.fixture(autouse=True)
def patch_store(store, monkeypatch):
    monkeypatch.setattr(bookings_svc, "store", store)


def _first_available_slot(store):
    for s in store.time_slots.values():
        if s.status == "available":
            return s
    raise RuntimeError("no available slot")


class TestReservationPreemption:

    def test_first_booking_succeeds_slot_becomes_booked(self, store):
        slot = _first_available_slot(store)
        payload = BookingCreate(slot_id=slot.id, member_id=1, contact_name="张三")
        booking = bookings_svc.create_booking(payload)

        assert booking.status == "pending"
        assert booking.slot_id == slot.id
        assert store.time_slots[slot.id].status == "booked"

    def test_second_booking_on_same_slot_rejected(self, store):
        slot = _first_available_slot(store)
        payload1 = BookingCreate(slot_id=slot.id, member_id=1, contact_name="张三")
        bookings_svc.create_booking(payload1)

        payload2 = BookingCreate(slot_id=slot.id, member_id=2, contact_name="李四")
        with pytest.raises(HTTPException) as exc_info:
            bookings_svc.create_booking(payload2)
        assert exc_info.value.status_code == 409

        assert store.time_slots[slot.id].status == "booked"

    def test_preemption_preserves_original_booking(self, store):
        slot = _first_available_slot(store)
        payload1 = BookingCreate(slot_id=slot.id, member_id=1, contact_name="张三")
        first = bookings_svc.create_booking(payload1)

        payload2 = BookingCreate(slot_id=slot.id, member_id=2, contact_name="李四")
        with pytest.raises(HTTPException):
            bookings_svc.create_booking(payload2)

        assert store.bookings[first.id].status == "pending"
        assert store.bookings[first.id].member_id == 1

    def test_different_slots_both_bookable(self, store):
        slots = [s for s in store.time_slots.values() if s.status == "available"]
        slot_a, slot_b = slots[0], slots[1]

        b1 = bookings_svc.create_booking(BookingCreate(slot_id=slot_a.id, member_id=1, contact_name="A"))
        b2 = bookings_svc.create_booking(BookingCreate(slot_id=slot_b.id, member_id=2, contact_name="B"))

        assert b1.status == "pending"
        assert b2.status == "pending"
        assert store.time_slots[slot_a.id].status == "booked"
        assert store.time_slots[slot_b.id].status == "booked"

    def test_booking_nonexistent_slot_raises_404(self, store):
        payload = BookingCreate(slot_id=9999, member_id=1, contact_name="X")
        with pytest.raises(HTTPException) as exc_info:
            bookings_svc.create_booking(payload)
        assert exc_info.value.status_code == 404

    def test_booking_nonexistent_member_raises_404(self, store):
        slot = _first_available_slot(store)
        payload = BookingCreate(slot_id=slot.id, member_id=9999, contact_name="X")
        with pytest.raises(HTTPException) as exc_info:
            bookings_svc.create_booking(payload)
        assert exc_info.value.status_code == 404
        assert store.time_slots[slot.id].status == "available"


class TestDiscountCalculation:

    def test_normal_member_no_discount(self):
        slot = TimeSlot(id=1, court_id=1, date="2025-01-01", label="08:00-10:00", price=60.0)
        member = Member(id=1, name="散客", level="普通", discount_rate=1.0)
        original, discount, payable = calculate_payable(slot, member)
        assert original == 60.0
        assert discount == 1.0
        assert payable == 60.0

    def test_silver_member_90_percent(self):
        slot = TimeSlot(id=1, court_id=1, date="2025-01-01", label="08:00-10:00", price=60.0)
        member = Member(id=2, name="李明", level="银卡", discount_rate=0.9)
        original, discount, payable = calculate_payable(slot, member)
        assert original == 60.0
        assert discount == 0.9
        assert payable == 54.0

    def test_gold_member_80_percent(self):
        slot = TimeSlot(id=1, court_id=1, date="2025-01-01", label="19:00-21:00", price=120.0)
        member = Member(id=3, name="王悦", level="金卡", discount_rate=0.8)
        original, discount, payable = calculate_payable(slot, member)
        assert original == 120.0
        assert discount == 0.8
        assert payable == 96.0

    def test_coach_member_70_percent(self):
        slot = TimeSlot(id=1, court_id=1, date="2025-01-01", label="14:00-16:00", price=80.0)
        member = Member(id=4, name="陈教练", level="教练", discount_rate=0.7)
        original, discount, payable = calculate_payable(slot, member)
        assert original == 80.0
        assert discount == 0.7
        assert payable == 56.0

    def test_discount_applied_in_booking(self, store):
        slot = store.time_slots[3]  # 120.0
        member = store.members[3]   # 金卡 0.8
        booking = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=member.id, contact_name="王悦")
        )
        assert booking.original_amount == 120.0
        assert booking.discount_rate == 0.8
        assert booking.payable_amount == 96.0

    def test_rounding_to_two_decimals(self):
        slot = TimeSlot(id=1, court_id=1, date="2025-01-01", label="08:00-10:00", price=33.33)
        member = Member(id=2, name="测试", level="银卡", discount_rate=0.9)
        original, discount, payable = calculate_payable(slot, member)
        assert payable == round(33.33 * 0.9, 2)


class TestDuplicateSettlement:

    def test_settle_pending_booking_succeeds(self, store):
        slot = _first_available_slot(store)
        booking = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=1, contact_name="张三")
        )
        assert booking.status == "pending"

        settled = bookings_svc.settle_booking(booking.id)
        assert settled.status == "paid"
        assert store.bookings[booking.id].status == "paid"

    def test_settle_already_paid_booking_idempotent(self, store):
        slot = _first_available_slot(store)
        booking = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=1, contact_name="张三")
        )
        first_settle = bookings_svc.settle_booking(booking.id)
        second_settle = bookings_svc.settle_booking(booking.id)

        assert first_settle.status == "paid"
        assert second_settle.status == "paid"
        assert first_settle.id == second_settle.id
        assert store.bookings[booking.id].status == "paid"

    def test_settle_preserves_slot_status_as_booked(self, store):
        slot = _first_available_slot(store)
        booking = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=1, contact_name="张三")
        )
        bookings_svc.settle_booking(booking.id)
        bookings_svc.settle_booking(booking.id)

        assert store.time_slots[slot.id].status == "booked"

    def test_settle_preserves_payment_amounts(self, store):
        slot = store.time_slots[3]  # 120.0
        booking = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=3, contact_name="王悦")
        )
        settled = bookings_svc.settle_booking(booking.id)

        assert settled.original_amount == booking.original_amount
        assert settled.discount_rate == booking.discount_rate
        assert settled.payable_amount == booking.payable_amount

    def test_settle_nonexistent_booking_raises_404(self, store):
        with pytest.raises(HTTPException) as exc_info:
            bookings_svc.settle_booking(9999)
        assert exc_info.value.status_code == 404

    def test_settle_canceled_booking_rejected(self, store):
        slot = _first_available_slot(store)
        booking = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=1, contact_name="张三")
        )
        bookings_svc.cancel_booking(booking.id)
        assert store.bookings[booking.id].status == "canceled"
        assert store.time_slots[slot.id].status == "available"

        with pytest.raises(HTTPException) as exc_info:
            bookings_svc.settle_booking(booking.id)
        assert exc_info.value.status_code == 409

        assert store.bookings[booking.id].status == "canceled"
        assert store.time_slots[slot.id].status == "available"

    def test_settle_canceled_booking_after_rebook_protects_new_booking(self, store):
        slot = _first_available_slot(store)
        b1 = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=1, contact_name="张三")
        )
        bookings_svc.cancel_booking(b1.id)

        b2 = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=2, contact_name="李四")
        )
        assert store.time_slots[slot.id].status == "booked"

        with pytest.raises(HTTPException) as exc_info:
            bookings_svc.settle_booking(b1.id)
        assert exc_info.value.status_code == 409

        assert store.bookings[b1.id].status == "canceled"
        assert store.bookings[b2.id].status == "pending"
        assert store.time_slots[slot.id].status == "booked"


class TestCancelRelease:

    def test_cancel_pending_booking_releases_slot(self, store):
        slot = _first_available_slot(store)
        booking = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=1, contact_name="张三")
        )
        assert store.time_slots[slot.id].status == "booked"

        canceled = bookings_svc.cancel_booking(booking.id)
        assert canceled.status == "canceled"
        assert store.time_slots[slot.id].status == "available"

    def test_cancel_paid_booking_releases_slot(self, store):
        slot = _first_available_slot(store)
        booking = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=1, contact_name="张三")
        )
        bookings_svc.settle_booking(booking.id)
        assert store.time_slots[slot.id].status == "booked"

        canceled = bookings_svc.cancel_booking(booking.id)
        assert canceled.status == "canceled"
        assert store.time_slots[slot.id].status == "available"

    def test_rebook_after_cancel_succeeds(self, store):
        slot = _first_available_slot(store)
        b1 = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=1, contact_name="张三")
        )
        bookings_svc.cancel_booking(b1.id)
        assert store.time_slots[slot.id].status == "available"

        b2 = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=2, contact_name="李四")
        )
        assert b2.status == "pending"
        assert store.time_slots[slot.id].status == "booked"
        assert b2.member_id == 2

    def test_cancel_preserves_booking_record(self, store):
        slot = _first_available_slot(store)
        booking = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=1, contact_name="张三")
        )
        original_amount = booking.payable_amount
        canceled = bookings_svc.cancel_booking(booking.id)

        assert canceled.id == booking.id
        assert canceled.payable_amount == original_amount
        assert booking.id in store.bookings
        assert store.bookings[booking.id].status == "canceled"

    def test_cancel_nonexistent_booking_raises_404(self, store):
        with pytest.raises(HTTPException) as exc_info:
            bookings_svc.cancel_booking(9999)
        assert exc_info.value.status_code == 404

    def test_cancel_and_rebook_full_lifecycle(self, store):
        slot = store.time_slots[3]  # 120.0
        member = store.members[3]   # 金卡 0.8

        b1 = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=member.id, contact_name="王悦")
        )
        assert b1.payable_amount == 96.0
        assert store.time_slots[slot.id].status == "booked"

        bookings_svc.settle_booking(b1.id)
        assert store.bookings[b1.id].status == "paid"

        bookings_svc.cancel_booking(b1.id)
        assert store.bookings[b1.id].status == "canceled"
        assert store.time_slots[slot.id].status == "available"

        b2 = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=1, contact_name="散客")
        )
        assert b2.payable_amount == 120.0
        assert store.time_slots[slot.id].status == "booked"

        bookings_svc.settle_booking(b2.id)
        assert store.bookings[b2.id].status == "paid"
        assert store.time_slots[slot.id].status == "booked"

    def test_double_cancel_rejected(self, store):
        slot = _first_available_slot(store)
        booking = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=1, contact_name="张三")
        )
        bookings_svc.cancel_booking(booking.id)
        assert store.bookings[booking.id].status == "canceled"
        assert store.time_slots[slot.id].status == "available"

        with pytest.raises(HTTPException) as exc_info:
            bookings_svc.cancel_booking(booking.id)
        assert exc_info.value.status_code == 409

        assert store.bookings[booking.id].status == "canceled"
        assert store.time_slots[slot.id].status == "available"

    def test_cancel_after_rebook_protects_new_booking_slot(self, store):
        slot = _first_available_slot(store)
        b1 = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=1, contact_name="张三")
        )
        bookings_svc.cancel_booking(b1.id)

        b2 = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=2, contact_name="李四")
        )
        assert store.time_slots[slot.id].status == "booked"
        assert store.bookings[b2.id].status == "pending"

        with pytest.raises(HTTPException) as exc_info:
            bookings_svc.cancel_booking(b1.id)
        assert exc_info.value.status_code == 409

        assert store.bookings[b1.id].status == "canceled"
        assert store.bookings[b2.id].status == "pending"
        assert store.time_slots[slot.id].status == "booked"

    def test_cancel_does_not_revert_admin_blocked_slot(self, store):
        slot = _first_available_slot(store)
        booking = bookings_svc.create_booking(
            BookingCreate(slot_id=slot.id, member_id=1, contact_name="张三")
        )
        assert store.time_slots[slot.id].status == "booked"

        store.time_slots[slot.id] = slot.model_copy(update={"status": "blocked"})

        canceled = bookings_svc.cancel_booking(booking.id)
        assert canceled.status == "canceled"
        assert store.time_slots[slot.id].status == "blocked"
