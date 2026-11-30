from typing import List
from pydantic import BaseModel, Field


class BorrowerRequest(BaseModel):
    limit_bal: float = Field(..., gt=0, description="Total credit limit (> 0)")
    sex: int = Field(..., ge=1, le=2, description="1 = male, 2 = female")
    education: int = Field(..., ge=0, le=6, description="Education level code (0-6)")
    marriage: int = Field(..., ge=0, le=3, description="Marital status code (0-3)")
    age: int = Field(..., ge=18, le=100, description="Applicant age in years")

    pay_0: int = Field(..., ge=-2, le=9)
    pay_2: int = Field(..., ge=-2, le=9)
    pay_3: int = Field(..., ge=-2, le=9)
    pay_4: int = Field(..., ge=-2, le=9)
    pay_5: int = Field(..., ge=-2, le=9)
    pay_6: int = Field(..., ge=-2, le=9)

    bill_amt1: float
    bill_amt2: float
    bill_amt3: float
    bill_amt4: float
    bill_amt5: float
    bill_amt6: float

    pay_amt1: float = Field(..., ge=0)
    pay_amt2: float = Field(..., ge=0)
    pay_amt3: float = Field(..., ge=0)
    pay_amt4: float = Field(..., ge=0)
    pay_amt5: float = Field(..., ge=0)
    pay_amt6: float = Field(..., ge=0)


class DriverExplanation(BaseModel):
    feature: str
    label: str
    value: float
    shap_impact: float
    direction: str


class ScoreResponse(BaseModel):
    default_probability: float
    decision_threshold: float
    flagged_default: bool
    risk_tier: str
    top_drivers: List[DriverExplanation]