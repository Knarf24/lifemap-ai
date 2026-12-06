"""The LifeNeedsProfile data contract and the check every saved profile goes through.

Kept in its own module so that AI_interact and chat_features can both use it
without importing each other.
"""
import math
from typing import List, Optional

from pydantic import BaseModel, Field


# 1. Define the shared data contract verbatim from the workflow document
class LifeNeedsProfile(BaseModel):
    annualIncome: Optional[float] = None
    spouseAnnualIncome: Optional[float] = None
    numberOfDependents: Optional[int] = None
    childrenAges: Optional[List[int]] = Field(default_factory=list)
    mortgageBalance: Optional[float] = None
    otherDebt: Optional[float] = None
    finalExpenses: Optional[float] = None
    desiredAnnualIncome: Optional[float] = None
    incomeReplacementYears: Optional[int] = None
    collegeFundingNeed: Optional[float] = None
    existingLifeInsurance: Optional[float] = None
    availableAssets: Optional[float] = None
    inflationRate: Optional[float] = None
    investmentReturnRate: Optional[float] = None


FIELDS = set(LifeNeedsProfile.model_fields)
COUNTS = {"numberOfDependents", "incomeReplacementYears"}
RATES = {"inflationRate", "investmentReturnRate"}


def clean_profile(value):
    if not isinstance(value, dict):
        raise ValueError("Profile must be an object.")
    result = {}
    for key, item in value.items():
        if key not in FIELDS or item is None:
            continue
        if key == "childrenAges":
            if not isinstance(item, list) or len(item) > 30 or any(
                isinstance(age, bool) or not isinstance(age, int) or not 0 <= age <= 120 for age in item
            ):
                raise ValueError("Children's ages must be whole numbers from 0 to 120.")
        elif isinstance(item, bool) or not isinstance(item, (float, int)) or not math.isfinite(item) or item < 0:
            raise ValueError("Profile values must be non-negative numbers.")
        elif key in COUNTS and (int(item) != item or item > 120):
            raise ValueError("Counts must be whole numbers from 0 to 120.")
        elif key in RATES and item > 1:
            raise ValueError("Rates must be fractions between 0 and 1.")
        result[key] = item
    return result
