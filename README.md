# Download Steps

### 1. Prerequisites

- Python 3.10+
- A CSV file of the Superstore dataset: ((https://www.kaggle.com/datasets/vivek468/superstore-dataset-final)
)

### 2. Clone & Set Up

```bash
# Clone the repo
git clone https://github.com/Biehnstalk1912/Superstore_Profit_Predictor
cd ds-portfolio

# Create and activate a virtual environment
python -m venv env
source env/bin/activate        # Windows: env\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download Dataset

# Linux/Mac
cp ~/Downloads/superstore.csv data/

# Windows (PowerShell)
copy $env:USERPROFILE\Downloads\superstore.csv data\

### 3. Train the model

In a terminal run:

python train_model.py


### 4. Run the app

In a terminal run:

python app.py


### Superstore Profit Predictor Data Analysis

A Flask web app that predicts whether a new order will make or lose money,
trained on the Superstore dataset. 

(https://www.kaggle.com/datasets/vivek468/superstore-dataset-final)


## Central Problem

Store managers want to flag loss-making orders before shipping. 
What shipped products are profitable?
What are the main drivers behind their profitability?

We use a random forest classifier and regressor to predict profitablity using several features (listed below) that may have a significant influence. For our classification forest our target varet variable is the binary variable 'is_profitable' which is a 1 for a profitable product and 0 for a unprofitable product. The regressor uses the continous numeric variable for profit as its target.

## Detailed schema

| Step | Detail |
|------|--------|
| Features | Sales, Quantity, Discount, Category, Sub-Category, Segment, Region, Ship Mode |
| Targets | `is_profitable` (binary), `Profit` (continuous) |
| Models | Random Forest Classifier + Regressor (200 trees, max_depth=15) |
| Split | 80/20 stratified |
| Encoding | One-hot for categoricals |


The classifier decides whether an order is profitable or loss-making giving a respective 1 or 0. The regressor provides an approximate dollar estimate. When they disagree, the classifier wins.


## Metrics (Test Set)

| Metric | Value | What It Means |
|--------|-------|---------------|
| Classification accuracy | 94% | Correctly labels profit/loss 94 out of 100 times |
| Loss precision | 94% | When it says "loss," it's right 94% of the time |
| Loss recall | 76% | Catches 76% of actual losses; ~24% slip through |
| MAE (profit $) | $81.32 | On average, the dollar estimate is off by ~$81 |
| Regression R² | ~0 | Can't predict the exact dollar amount reliably |

## Key Findings

1. Discount is the #1 feature (57% importance). Orders above 20% discount lose money ~97% of the time.
2. Sales is the second feature (12% importance), followed by Quantity (5%).
3. Sub-category margin varies wildly: Technology (~17%) vs. Furniture (~2.5%).
4. Region matters less than expected: Central and West appear in the top 10, but their combined importance is under 5%.
5. The classifcation model is both accurate and precise. The regression can't predict reliably. 

## Limitations 

- Trained on a single year of data; seasonality not captured.
- No customer-level features (repeat purchase rate, LTV).
- Regression R² near zero — the model is better as a direction indicator than a dollar predictor.
- Sub-category is optional; when omitted, all sub-category dummies default to 0.
- Extreme discounts (>50%): The dataset contains no orders with discounts this extreme, so the model has insufficient examples to learn the pattern. 
- Classifier confidence < 50%: When the model is less certain than a coin flip, the prediction should be treated as unreliable. The UI still displays the result but the low confidence bar signals uncertainty.