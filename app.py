from flask import Flask, render_template, request, jsonify, redirect, url_for
from flask_nav3 import Nav
from flask_nav3.elements import Navbar, View
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.orm import Mapped, mapped_column
from datetime import datetime, timezone
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///predictions.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
    "pool_pre_ping": True,
    "connect_args": {"timeout": 10}
}

nav = Nav()
db = SQLAlchemy(app)


class Prediction(db.Model):
    id: Mapped[int] = mapped_column(primary_key=True)
    sales: Mapped[float] = mapped_column()
    quantity: Mapped[int] = mapped_column()
    discount: Mapped[float] = mapped_column()
    category: Mapped[str] = mapped_column()
    sub_category: Mapped[str] = mapped_column(default="")
    segment: Mapped[str] = mapped_column()
    region: Mapped[str] = mapped_column()
    ship_mode: Mapped[str] = mapped_column()
    is_profit: Mapped[int] = mapped_column()
    profit_conf: Mapped[float] = mapped_column()
    profit_est: Mapped[float] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(default=lambda: datetime.now(timezone.utc))


clf = joblib.load("model/classifier.pkl")
reg = joblib.load("model/regressor.pkl")
feature_names = joblib.load("model/feature_names.pkl")

CATEGORIES = ["Furniture", "Office Supplies", "Technology"]
SUB_CATEGORIES = {
    "Furniture": ["Bookcases", "Chairs", "Furnishings", "Tables"],
    "Office Supplies": [
        "Appliances", "Art", "Binders", "Envelopes", "Labels",
        "Paper", "Storage", "Supplies"
    ],
    "Technology": ["Accessories", "Machines", "Phones", "Storage"]
}
SEGMENTS = ["Consumer", "Corporate", "Home Office"]
REGIONS = ["Central", "East", "South", "West"]
SHIP_MODES = ["First Class", "Second Class", "Standard Class", "Same Day"]


def build_feature_row(sales, quantity, discount,
                      category, sub_category, segment, region, ship_mode):
    row = pd.DataFrame([{
        "Sales": sales,
        "Quantity": quantity,
        "Discount": discount,
        "Category": category,
        "Sub-Category": sub_category if sub_category else "Unknown",
        "Segment": segment,
        "Region": region,
        "Ship Mode": ship_mode
    }])
    row = pd.get_dummies(row, columns=["Category", "Sub-Category",
                                       "Segment", "Region", "Ship Mode"])
    return row.reindex(columns=feature_names, fill_value=0)


def get_reasons(discount_pct, category, sub_category, sales, quantity):
    """Generate plain-English explanations for the result."""
    reasons = []
    if discount_pct >= 100:
        reasons.append("Giving the product away for free means zero revenue — guaranteed loss.")
    elif discount_pct > 50:
        reasons.append(f"A {discount_pct:.0f}% discount slashes your revenue. At this level, almost every order loses money.")
    elif discount_pct > 20:
        reasons.append(f"A {discount_pct:.0f}% discount significantly reduces margin. Orders above 20% discount lose money ~97% of the time in this dataset.")
    elif discount_pct > 0:
        reasons.append(f"A {discount_pct:.0f}% discount is moderate — margin is still healthy.")
    else:
        reasons.append("No discount applied — full price margin.")

    if category == "Furniture":
        reasons.append("Furniture has the lowest margin of all categories (~2.5%), so even small discounts push it into the red.")
    elif category == "Technology":
        reasons.append("Technology has the highest margin (~17%), so it can absorb discounts better than other categories.")
    elif category == "Office Supplies":
        reasons.append("Office Supplies has moderate margins — discounts above ~30% typically cause losses.")

    if sales < 50:
        reasons.append("Low order value means fixed costs (shipping, handling) eat into the margin.")
    elif sales > 500:
        reasons.append("High order value gives more absolute profit even at reduced margins.")

    return reasons


nav.register_element('top', Navbar(
    'Superstore Profit Predictor',
    View('Home', 'return_index'),
    View('Predict', 'predict'),
    View('History', 'history')
))
nav.init_app(app)


with app.app_context():
    db.create_all()


@app.route('/')
def return_index():
    return render_template('index.html')


@app.route("/predict", methods=["GET", "POST"])
def predict():
    error = None
    result = None

    if request.method == "POST":
        try:
            price_raw = request.form.get("price", "").strip()
            quantity_raw = request.form.get("quantity", "").strip()
            discount_raw = request.form.get("discount", "").strip()
            category = request.form.get("category", "").strip()
            sub_category = request.form.get("sub_category", "").strip()
            segment = request.form.get("segment", "").strip()
            region = request.form.get("region", "").strip()
            ship_mode = request.form.get("ship_mode", "").strip()

            if not price_raw or not quantity_raw or not discount_raw:
                raise ValueError("Price, Quantity, and Discount are required")
            if not category:
                raise ValueError("Category is required")

            price = float(price_raw)
            quantity = int(quantity_raw)
            discount_pct = float(discount_raw)

            if price < 0 or quantity <= 0 or not (0 <= discount_pct <= 100):
                raise ValueError("Invalid input values")

            discount = discount_pct / 100.0
            sales = price * quantity * (1 - discount)
            

            if discount_pct >= 100:
                profit_est = -price * quantity
                profit_conf = 1.0
                is_profit = 0
            else:
                row = build_feature_row(sales, quantity, discount,
                                        category, sub_category, segment,
                                        region, ship_mode)
                is_profit = int(clf.predict(row)[0])
                profit_conf = float(clf.predict_proba(row)[0][is_profit])
                profit_est = float(reg.predict(row)[0])
                if is_profit == 0 and profit_est > 0:
                    profit_est = -abs(profit_est)
                elif is_profit == 1 and profit_est < 0:
                    profit_est = abs(profit_est)

            reasons = get_reasons(discount_pct, category, sub_category, sales, quantity)

            record = Prediction(
                sales=sales, quantity=quantity, discount=discount,
                category=category, sub_category=sub_category,
                segment=segment, region=region, ship_mode=ship_mode,
                is_profit=is_profit, profit_conf=profit_conf,
                profit_est=profit_est
            )
            db.session.add(record)
            db.session.commit()

            result = {
                "is_profit": is_profit,
                "profit_conf": profit_conf,
                "profit_est": profit_est,
                "reasons": reasons,
                "inputs": {
                    "price": price,
                    "quantity": quantity,
                    "discount": discount_pct,
                    "sales": sales,
                    "category": category,
                    "sub_category": sub_category,
                    "segment": segment,
                    "region": region,
                    "ship_mode": ship_mode
                }
            }
        except (ValueError, KeyError) as e:
            db.session.rollback()
            error = f"Invalid input: {e}"

    return render_template("predict.html", result=result, error=error,
                           categories=CATEGORIES,
                           sub_categories=SUB_CATEGORIES,
                           segments=SEGMENTS,
                           regions=REGIONS,
                           ship_modes=SHIP_MODES)


@app.route("/history")
def history():
    predictions = db.session.query(Prediction).order_by(Prediction.created_at.desc()).all()
    return render_template("history.html", predictions=predictions)


@app.route("/history/<int:id>/delete", methods=["POST"])
def delete_prediction(id):
    prediction = db.session.get(Prediction, id)
    if prediction:
        db.session.delete(prediction)
        db.session.commit()
    return redirect(url_for('history'))


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json()
    try:
        sub_category = data.get("sub_category", "")
        row = build_feature_row(
            float(data["sales"]), int(data["quantity"]),
            float(data["discount"]), data["category"],
            sub_category, data["segment"],
            data["region"], data["ship_mode"]
        )
        is_profit = int(clf.predict(row)[0])
        profit_est = float(reg.predict(row)[0])
        if is_profit == 0 and profit_est > 0:
            profit_est = -abs(profit_est)
        elif is_profit == 1 and profit_est < 0:
            profit_est = abs(profit_est)
        return jsonify({
            "is_profitable": bool(is_profit),
            "estimated_profit": round(profit_est, 2),
            "confidence": round(float(clf.predict_proba(row)[0][is_profit]), 4)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)   