"""Load any business sales CSV and detect its schema.

Generic by design: column names differ between businesses, so common
aliases are recognised (``order_date``/``date``, ``item``/``product``,
``qty``/``quantity``, ``sales``/``revenue``/``amount`` ...). If there is
no revenue column but quantity and unit price exist, revenue is computed.
Standard library only.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ALIASES = {
    "date": ("date", "order_date", "sale_date", "transaction_date", "day"),
    "product": ("product", "item", "product_name", "sku", "description"),
    "customer": ("customer", "client", "customer_name", "buyer", "account"),
    "quantity": ("quantity", "qty", "units", "units_sold", "count"),
    "unit_price": ("unit_price", "price", "unit_cost", "rate"),
    "revenue": ("revenue", "sales", "amount", "total", "sales_amount", "value"),
    "returns": ("returns", "returned", "returns_qty", "refunds"),
    "region": ("region", "territory", "area", "location"),
    "category": ("category", "segment", "department", "type"),
}

_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d", "%d-%m-%Y", "%Y-%m-%d %H:%M:%S")


def _normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def parse_number(raw) -> float:
    if raw is None:
        return 0.0
    text = str(raw).replace(",", "").replace("$", "").strip()
    if text in ("", "-", "—"):
        return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def parse_date(raw) -> datetime | None:
    text = str(raw or "").strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


@dataclass
class Record:
    date: datetime | None
    product: str
    customer: str
    quantity: float
    revenue: float
    returns: float = 0.0
    region: str = ""
    category: str = ""


@dataclass
class Dataset:
    records: list[Record]
    columns: dict[str, str]  # canonical name -> original header
    source: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def has_returns(self) -> bool:
        return "returns" in self.columns

    @property
    def has_region(self) -> bool:
        return "region" in self.columns

    @property
    def has_category(self) -> bool:
        return "category" in self.columns


def detect_schema(headers: list[str]) -> dict[str, str]:
    normalised = {_normalise(h): h for h in headers}
    schema: dict[str, str] = {}
    for canonical, aliases in ALIASES.items():
        for alias in aliases:
            if alias in normalised:
                schema[canonical] = normalised[alias]
                break
    return schema


def load_csv(path: str | Path) -> Dataset:
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        headers = reader.fieldnames or []
        schema = detect_schema(headers)
        warnings: list[str] = []
        if "revenue" not in schema and not {"quantity", "unit_price"} <= set(schema):
            warnings.append("no revenue column and no quantity x unit_price pair; revenue treated as 0")
        records: list[Record] = []
        for row in reader:
            def get(canonical: str) -> str:
                header = schema.get(canonical)
                return str(row.get(header, "") or "").strip() if header else ""

            quantity = parse_number(get("quantity")) or 1.0
            if "revenue" in schema:
                revenue = parse_number(get("revenue"))
            else:
                revenue = quantity * parse_number(get("unit_price"))
            records.append(
                Record(
                    date=parse_date(get("date")),
                    product=get("product") or "Unknown product",
                    customer=get("customer") or "Unknown customer",
                    quantity=quantity,
                    revenue=revenue,
                    returns=parse_number(get("returns")),
                    region=get("region"),
                    category=get("category"),
                )
            )
    return Dataset(records=records, columns=schema, source=str(path), warnings=warnings)
