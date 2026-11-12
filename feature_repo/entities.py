"""Feast entities for the Credit Risk Continuous Training platform."""

from feast import Entity, ValueType

customer = Entity(
    name="customer",
    join_keys=["customer_id"],
    value_type=ValueType.STRING,
    description="Unique customer identifier for credit risk & transaction scoring.",
)

