# ======================================
# Healthcare Data Analysis Project
# ======================================

# Objective:
# Analyze patient data to identify cost drivers, risk patterns,
# and key business insights


# ======================================
# Import Libraries
# ======================================

import pandas as pd
import matplotlib.pyplot as plt


# ======================================
# Load Dataset
# ======================================

df = pd.read_csv("healthcare_data.csv")


# ======================================
# Data Preview
# ======================================

print("\n--- DATA PREVIEW ---")
print(df.head())


# ======================================
# Data Information
# ======================================

print("\n--- DATA INFO ---")
df.info()


# ======================================
# Summary Statistics
# ======================================

print("\n--- SUMMARY STATISTICS ---")
print(df.describe())


# ======================================
# Total and Average Treatment Cost
# ======================================

total_cost = df["Treatment_Cost"].sum()
avg_cost = df["Treatment_Cost"].mean()

print("\n--- COST OVERVIEW ---")
print("Total Cost:", total_cost)
print("Average Cost:", avg_cost)


# ======================================
# Cost Analysis by Disease
# ======================================

cost_by_disease = df.groupby("Disease")["Treatment_Cost"].sum()

print("\n--- COST BY DISEASE ---")
print(cost_by_disease)

# Insight:
# Cardio and Diabetes are the main cost drivers in the dataset.


# ======================================
# Cost Analysis by Region
# ======================================

cost_by_region = df.groupby("Region")["Treatment_Cost"].sum()

print("\n--- COST BY REGION ---")
print(cost_by_region)

# Insight:
# Certain regions generate higher healthcare costs due to a higher concentration of high-risk patients.


# ======================================
# Cost Analysis by Risk Level
# ======================================

cost_by_risk = df.groupby("Risk_Level")["Treatment_Cost"].sum()

print("\n--- COST BY RISK LEVEL ---")
print(cost_by_risk)

# Insight:
# High-risk patients contribute the largest share of total healthcare costs.


# ======================================
# Correlation Analysis
# ======================================

print("\n--- CORRELATION ANALYSIS ---")

correlation = df[["Age", "Hospital_Visits", "Treatment_Cost"]].corr()
print(correlation)

# Insight:
# Treatment cost is strongly correlated with hospital visits,
# indicating frequent hospital usage as a key cost driver.


# ======================================
# Segmentation: Risk Level (Average Cost)
# ======================================

risk_avg_cost = df.groupby("Risk_Level")["Treatment_Cost"].mean()

print("\n--- AVERAGE COST BY RISK LEVEL ---")
print(risk_avg_cost)

# Insight:
# High-risk patients incur significantly higher average treatment costs.


# ======================================
# Segmentation: Age Groups
# ======================================

df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0, 40, 60, 100],
    labels=["Young", "Middle", "Senior"]
)

age_group_cost = df.groupby("Age_Group")["Treatment_Cost"].mean()

print("\n--- COST BY AGE GROUP ---")
print(age_group_cost)

# Insight:
# Senior patients generate the highest healthcare costs,
# confirming age as a key factor in healthcare expenditure.


# ======================================
# Visualization: Cost by Disease
# ======================================

cost_by_disease.plot(kind="bar")
plt.title("Total Treatment Cost by Disease")
plt.xlabel("Disease")
plt.ylabel("Total Cost")
plt.tight_layout()
plt.savefig("cost_by_disease.png")  # Save the figure
plt.show()


# ======================================
# Visualization: Cost by Region
# ======================================

cost_by_region.plot(kind="bar")
plt.title("Total Treatment Cost by Region")
plt.xlabel("Region")
plt.ylabel("Total Cost")
plt.tight_layout()
plt.savefig("cost_by_region.png")  # Save the figure            
plt.show()


# ======================================
# Visualization: Cost by Risk Level
# ======================================

cost_by_risk.plot(kind="bar")
plt.title("Total Cost by Risk Level")
plt.xlabel("Risk Level")
plt.ylabel("Total Cost")
plt.tight_layout()
plt.savefig("cost_by_risk.png")  # Save the figure          
plt.show()


# ======================================
# Visualization: Age Group Analysis
# ======================================

age_group_cost.plot(kind="bar")
plt.title("Average Cost by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Average Cost")
plt.tight_layout()
plt.savefig("age_group_cost.png")  # Save the figure
plt.show()


# ======================================
# Visualization: Age vs Treatment Cost
# ======================================

plt.scatter(df["Age"], df["Treatment_Cost"])
plt.title("Age vs Treatment Cost")
plt.xlabel("Age")
plt.ylabel("Cost")
plt.tight_layout()
plt.savefig("age_vs_cost.png")  # Save the figure
plt.show()


# ======================================
# Visualization: Hospital Visits vs Cost
# ======================================

plt.scatter(df["Hospital_Visits"], df["Treatment_Cost"])
plt.title("Hospital Visits vs Treatment Cost")
plt.xlabel("Hospital Visits")
plt.ylabel("Cost")
plt.tight_layout()
plt.savefig("hospital_visits_vs_cost.png")  # Save the figure
plt.show()


# ======================================
# Final Business Summary
# ======================================

print("\n--- FINAL INSIGHTS ---")

print("""
- Cardio and Diabetes are the primary cost drivers.
- High-risk patients generate the highest costs.
- Hospital visits are strongly linked to increased treatment costs.
- Senior patients represent the most expensive patient segment.
- Cost distribution varies across regions, indicating potential optimization opportunities.
""")