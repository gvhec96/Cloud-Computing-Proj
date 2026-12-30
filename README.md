# Cloud-Computing-Proj
Final semester Cloud Computing Project titled "Market Basket Analysis using FP-Growth in PySpark" that I did with Mothi and Shashi under Prof Sunandan Chakraborty at IU Indy

# Market Basket Analysis using FP-Growth in PySpark

Mining product co-purchase patterns from the Instacart grocery dataset (3M+ orders, 200K+ users) with the FP-Growth algorithm in Spark MLlib, then using the resulting association rules to recommend products for a given shopping basket.

> Course project for **INFO-H516: Cloud Computing for Data Science**, Fall 2023
> Luddy School of Informatics, Computing, and Engineering, Indianapolis

## Table of Contents

- [Overview](#overview)
- [Tech Stack](#tech-stack)
- [Dataset](#dataset)
- [Workflow](#workflow)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Model](#model)
- [Results](#results)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Limitations and Future Work](#limitations-and-future-work)
- [Team](#team)
- [References](#references)

## Overview

Market Basket Analysis identifies products that customers tend to buy together. Retailers can use these patterns for product placement, promotions, inventory planning and personalized recommendations.

This project:

- Explores ordering behavior by day, hour and department with Spark SQL
- Converts raw order data into one basket of products per order
- Mines frequent itemsets and association rules with FP-Growth
- Recommends products for new baskets
- Reviews the rules using support, confidence and lift

**Why FP-Growth?** Unlike Apriori, it avoids candidate generation and repeated database scans by compressing transactions into an FP-Tree, which makes it well suited to large datasets.

## Tech Stack

- **Processing:** Apache Spark 3.2.0 (PySpark, Spark SQL)
- **Modeling:** Spark MLlib (`pyspark.ml.fpm.FPGrowth`)
- **Visualization:** Matplotlib, Pandas
- **Environment:** Google Colab, Google Drive

## Dataset

[Instacart Online Grocery Shopping Dataset 2017](https://www.kaggle.com/competitions/instacart-market-basket-analysis/data): an anonymized, relational set of files with 4 to 100 orders per user.

| File | Description | Size |
|------|-------------|------|
| `orders.csv` | Order metadata (user, day, hour, days since prior order) | 3.4M rows, 206K users |
| `products.csv` | Product names with aisle and department IDs | 50K rows |
| `aisles.csv` | Aisle names | 134 rows |
| `departments.csv` | Department names | 21 rows |
| `order_products__prior.csv` | Products in previous orders | 3.2M orders |
| `order_products__train.csv` | Products in training orders | 131K orders |

The EDA uses the full `orders` table. The FP-Growth model is trained on the 131K orders in `order_products__train.csv`.

The data is not included in this repository. Please download it from Kaggle.

## Workflow

```mermaid
flowchart LR
    A[Data Ingestion] --> B[Pre-processing]
    B --> C[EDA]
    C --> D[Visualizations]
    A --> E[Data Manipulation]
    E --> F[FP-Growth Model]
    F --> G[Association Rules]
    G --> H[Predictions]
    H --> I[Evaluation]
```

1. **Data ingestion:** Load the CSV files from Google Drive into Spark DataFrames and register them as temporary views.
2. **Pre-processing and EDA:** Aggregate orders by day and hour, and products by department.
3. **Data manipulation:** Join `products` with `order_products_train`, then group by `order_id` to build one basket per order.
4. **Modeling:** Fit FP-Growth and extract frequent itemsets and association rules.
5. **Prediction and evaluation:** Recommend items for two sample baskets and review the rule metrics.

## Exploratory Data Analysis

- **Day of week:** Sunday (600,905) and Monday (587,478) have the most orders. Thursday (426,339) has the fewest.
- **Hour of day:** Orders are concentrated between 10 AM and 4 PM, peaking at 10 AM (288,418). They are lowest around 3 to 4 AM.
- **Departments:** Personal care has the most unique products (6,563), followed by snacks (6,264) and pantry (5,371).

## Model

```python
from pyspark.ml.fpm import FPGrowth

fpgrowth = FPGrowth(itemsCol="items", minSupport=0.001, minConfidence=0)
model = fpgrowth.fit(baskets_ds)

model.freqItemsets        # frequent itemsets
model.associationRules    # if-then rules with confidence, lift and support
```

| Metric | Meaning |
|--------|---------|
| **Support** | How often the items appear together across all baskets |
| **Confidence** | Likelihood of buying the consequent, given the antecedent |
| **Lift** | Strength of the association relative to chance (above 1 is positive) |

## Results

### Most frequent itemsets (3 or more items)

| Itemset | Frequency |
|---------|-----------|
| Organic Hass Avocado, Organic Strawberries, Bag of Organic Bananas | 710 |
| Organic Raspberries, Organic Strawberries, Bag of Organic Bananas | 649 |
| Organic Baby Spinach, Organic Strawberries, Bag of Organic Bananas | 587 |
| Organic Raspberries, Organic Hass Avocado, Bag of Organic Bananas | 531 |
| Organic Hass Avocado, Organic Baby Spinach, Bag of Organic Bananas | 497 |

### Top association rules by confidence

| If a customer buys | They may also buy | Confidence | Lift | Support |
|--------------------|-------------------|------------|------|---------|
| Organic Raspberries, Organic Hass Avocado, Organic Strawberries | Bag of Organic Bananas | 0.598 | 5.07 | 0.0017 |
| Organic Cucumber, Organic Hass Avocado, Organic Strawberries | Bag of Organic Bananas | 0.547 | 4.64 | 0.0011 |
| Organic Kiwi, Organic Hass Avocado | Bag of Organic Bananas | 0.546 | 4.63 | 0.0014 |
| Organic Navel Orange, Organic Raspberries | Bag of Organic Bananas | 0.541 | 4.59 | 0.0012 |
| Yellow Onions, Strawberries | Banana | 0.536 | 3.75 | 0.0011 |

The 10 highest-confidence rules all recommend either bananas or organic bananas.

### Sample recommendations

| Basket | Items | Some of the recommended items |
|--------|-------|-------------------------------|
| 1 | Organic Hass Avocado, Organic Carrot Bunch, Organic Strawberries | Bag of Organic Bananas, Banana, Limes, Raspberries, Blackberries |
| 2 | Organic Fuji Apple, Organic Hass Avocado, Organic D'Anjou Pears, Organic Large Brown Grade AA Cage Free Eggs | Honeycrisp Apple, Limes, Raspberries, Seedless Red Grapes, Organic Yellow Onion |

### Evaluation

| Average metric | Basket 1 | Basket 2 |
|----------------|----------|----------|
| Confidence | 0.180 | 0.191 |
| Support | 0.0021 | 0.0018 |
| Lift | 2.69 | 3.05 |

Confidence and support are fairly low, but lift is well above 1, which suggests a positive association between the matched rules and the recommended items.

## Getting Started

### Prerequisites

- A Google account with access to Google Colab and Google Drive
- A Kaggle account to download the dataset

### Steps

1. **Clone the repository**

   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   ```

2. **Download the dataset** from [Kaggle](https://www.kaggle.com/competitions/instacart-market-basket-analysis/data) and unzip the CSV files.

3. **Upload the CSV files to Google Drive** in this folder:

   ```text
   MyDrive/CC_Project/
   ├── aisles.csv
   ├── departments.csv
   ├── order_products__prior.csv
   ├── order_products__train.csv
   ├── orders.csv
   └── products.csv
   ```

   If you use another folder, update the paths in the data import cell.

4. **Open the notebook in Google Colab** and run the cells in order. The first cells install Java 8, Spark 3.2.0 and `findspark`.

> **Note:** Spark 3.2.0 predates recent Python releases. If you see compatibility errors on a current Colab runtime, switch to a newer Spark version and update `SPARK_HOME`.

## Repository Structure

```text
.
├── Cloud_Proj_VSM_11_30.ipynb      # EDA, modeling, predictions and evaluation
├── Cloud_Proj_Report_Final.pdf     # Project report
└── README.md
```

## Limitations and Future Work

- **Popularity bias:** Bananas dominate the strongest rules because they are among the most frequently purchased items.
- **Unranked recommendations:** The 25 items shown per basket are the first 25 returned by Spark, not the 25 strongest. Ranking by confidence or lift would improve them.
- **Approximate evaluation:** The basket averages come from rules matching one item in each basket, not the full basket. There is no holdout evaluation such as precision@k.
- **Next steps:** Tune the support and confidence thresholds, train on the larger `prior` order set, and combine the rules with other recommendation methods.

## Team

- Vishal Harihar Ganapathy Krishnan
- Shashikant Reddy LNU
- Mothi Gowtham Ashok Kumar

All members contributed to dataset selection, EDA and modeling.

**Faculty:** Sunandan Chakraborty, Ph.D.

## References

1. [Instacart Online Grocery Shopping Dataset 2017](https://www.kaggle.com/competitions/instacart-market-basket-analysis/data)
2. [FP-Growth in Data Mining (Scaler)](https://www.scaler.com/topics/data-mining-tutorial/fp-growth-in-data-mining/)
3. [FP-Growth (Medium)](https://medium.com/@shruti.dhumne/fp-growth-d0bf62384292)
4. [Market Basket Analysis using PySpark's FPGrowth](https://towardsdatascience.com/market-basket-analysis-using-pysparks-fpgrowth-55c37ebd95c0)
5. [A Gentle Introduction on Market Basket Analysis: Association Rules](https://towardsdatascience.com/a-gentle-introduction-on-market-basket-analysis-association-rules-fa4b986a40ce)
6. [Project notebook on Google Colab](https://colab.research.google.com/drive/1KM2UmeC3pGFUM5zt2HqxtMiJyuwxcpt3?usp=sharing)
