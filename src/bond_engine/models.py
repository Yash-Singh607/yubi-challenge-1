"""Pydantic domain schemas and enums for the bond pricing & elasticity engine."""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator


class DayCountConvention(str, Enum):
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360_ISDA"


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class CalendarName(str, Enum):
    WEEKENDS_ONLY = "WEEKENDS_ONLY"
    US_NYSE = "US_NYSE"
    TARGET = "TARGET"
    INDIA_FIMMDA = "INDIA_FIMMDA"


class StubType(str, Enum):
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


class BondType(str, Enum):
    FIXED = "FIXED"
    ZERO_COUPON = "ZERO_COUPON"
    FLOATING = "FLOATING"
    STEP_UP = "STEP_UP"
    AMORTIZING = "AMORTIZING"
    CALLABLE = "CALLABLE"
    PUTABLE = "PUTABLE"


class InterpolationMethod(str, Enum):
    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    MONOTONE_CUBIC = "MONOTONE_CUBIC"
    LINEAR_ZERO = "LINEAR_ZERO"
    NELSON_SIEGEL_SVENSSON = "NSS"


class StepCouponEntry(BaseModel):
    effective_date: date
    coupon_rate: float = Field(..., ge=-0.10, le=1.0)


class AmortizationEntry(BaseModel):
    payment_date: Optional[date] = None
    period_index: Optional[int] = Field(default=None, ge=1)
    principal_fraction: float = Field(..., gt=0.0, le=1.0)


class OptionScheduleEntry(BaseModel):
    exercise_date: date
    strike_price: float = Field(..., gt=0.0, description="Clean strike per 100 face")


class TermSheet(BaseModel):
    bond_id: str
    bond_type: BondType = BondType.FIXED
    face_value: float = Field(default=100.0, gt=0.0)
    issue_date: date
    maturity_date: date
    dated_date: Optional[date] = None
    first_coupon_date: Optional[date] = None
    penultimate_coupon_date: Optional[date] = None
    coupon_rate: float = Field(default=0.05, ge=-0.10, le=1.0)
    frequency: int = Field(default=2, ge=0, le=12, description="Payments per year; 0 for zero-coupon")
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar: CalendarName = CalendarName.US_NYSE
    stub_type: StubType = StubType.SHORT_FRONT
    end_of_month: bool = True
    settlement_days: int = Field(default=2, ge=0, le=10)
    ex_dividend_days: int = Field(default=0, ge=0, le=30)

    # Floating-rate fields (FRN)
    floating_spread_bps: float = Field(default=0.0)
    floating_floor: Optional[float] = None
    floating_cap: Optional[float] = None
    index_fixing_rate: Optional[float] = Field(default=None, description="Known fixing for current accrual period")

    # Structured schedules
    step_schedule: list[StepCouponEntry] = Field(default_factory=list)
    amortization_schedule: list[AmortizationEntry] = Field(default_factory=list)
    equal_amortization: bool = False
    call_schedule: list[OptionScheduleEntry] = Field(default_factory=list)
    put_schedule: list[OptionScheduleEntry] = Field(default_factory=list)

    # Optional market quote / issuer rating metadata
    rating: str = "AA"
    sector: str = "CORPORATE"
    market_clean_price: Optional[float] = Field(default=None, gt=0.0)
    quoted_ytm: Optional[float] = None

    @model_validator(mode="after")
    def _validate_dates_and_schedules(self) -> "TermSheet":
        if self.maturity_date <= self.issue_date:
            raise ValueError(f"{self.bond_id}: maturity_date must be after issue_date")
        if self.bond_type == BondType.ZERO_COUPON:
            self.frequency = 0
            self.coupon_rate = 0.0
        elif self.frequency == 0:
            self.bond_type = BondType.ZERO_COUPON
        if self.amortization_schedule:
            total = sum(a.principal_fraction for a in self.amortization_schedule)
            if abs(total - 1.0) > 1e-6:
                raise ValueError(f"{self.bond_id}: amortization fractions must sum to 1.0, got {total}")
        if self.floating_floor is not None and self.floating_cap is not None:
            if self.floating_floor > self.floating_cap:
                raise ValueError(f"{self.bond_id}: floating_floor cannot exceed floating_cap")
        return self


class CurvePoint(BaseModel):
    tenor_years: float = Field(..., gt=0.0)
    rate: float = Field(..., ge=-0.10, le=1.0)


class MarketSnapshot(BaseModel):
    as_of_date: date
    curve_type: Literal["PAR", "ZERO"] = "PAR"
    compounding_frequency: int = Field(default=2, ge=0, le=12)
    interpolation: InterpolationMethod = InterpolationMethod.MONOTONE_CUBIC
    points: list[CurvePoint] = Field(..., min_length=2)
    credit_spreads_bps: dict[str, float] = Field(default_factory=dict)
    short_rate_vol: float = Field(default=0.012, gt=0.0, le=0.5)


class CashFlow(BaseModel):
    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    accrual_fraction: float
    coupon_rate: float
    notional_start: float
    coupon_amount: float
    principal_amount: float
    total_amount: float
    is_ex_dividend: bool = False


class PricingResult(BaseModel):
    bond_id: str
    settlement_date: date
    dirty_price: float
    clean_price: float
    accrued_interest: float
    ytm: Optional[float] = None
    ytc: Optional[float] = None
    ytw: Optional[float] = None
    macaulay_duration: float
    modified_duration: float
    effective_duration: float
    dv01: float
    convexity: float
    z_spread_bps: Optional[float] = None
    g_spread_bps: Optional[float] = None
    oas_bps: Optional[float] = None
    option_value: float = 0.0
    cash_flows_count: int


class DemandPoint(BaseModel):
    price: Optional[float] = Field(default=None, gt=0.0)
    yield_rate: Optional[float] = Field(default=None, ge=-0.10, le=1.0)
    quantity: float = Field(..., ge=0.0)
    investor_id: Optional[str] = None


class DemandBook(BaseModel):
    issue_id: str
    bond: TermSheet
    target_issue_amount: float = Field(..., gt=0.0)
    min_price: float = Field(default=80.0, gt=0.0)
    max_price: float = Field(default=120.0, gt=0.0)
    model_type: Literal["ORDER_BOOK", "CONSTANT_ELASTICITY", "LOGISTIC"] = "ORDER_BOOK"
    orders: list[DemandPoint] = Field(default_factory=list)
    # Parametric parameters when model_type != ORDER_BOOK
    base_quantity: float = Field(default=1_000_000.0, gt=0.0)
    reference_price: float = Field(default=100.0, gt=0.0)
    elasticity_epsilon: float = Field(default=4.5, gt=0.0)
    logistic_steepness: float = Field(default=0.35, gt=0.0)


class ClearingResult(BaseModel):
    issue_id: str
    model_type: str
    target_issue_amount: float
    clearing_price: float
    clearing_yield: Optional[float]
    allocated_quantity: float
    bid_to_cover_ratio: float
    gross_proceeds: float
    point_price_elasticity: float
    arc_price_elasticity: float
    yield_elasticity: float
    proceeds_maximizing_price: float
    max_proceeds: float
