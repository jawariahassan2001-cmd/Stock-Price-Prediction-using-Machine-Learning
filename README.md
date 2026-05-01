
# Stock Price Prediction using Machine Learning

##  Objective
Use historical stock market data to predict the next day's 
closing price using regression models.

##  Tools & Libraries
- Python
- yfinance (live data from Yahoo Finance)
- Pandas & NumPy
- Scikit-learn (Linear Regression & Random Forest)
- Matplotlib & Seaborn

## Models Used
| Model | Description |
|---|---|
| Linear Regression | Simple, fast, good baseline model |
| Random Forest | Powerful ensemble model, handles complex patterns |

## Features Used to Predict
- Open Price
- High Price
- Low Price
- Volume

##  Target
- Close Price (next day)

##  How to Run
```bash
pip install yfinance scikit-learn pandas numpy matplotlib seaborn
python stock_prediction.py
```

##  Key Insight
Random Forest outperformed Linear Regression with a 
higher R² score — proving that stock data has 
non-linear patterns that simple regression can't fully capture.
