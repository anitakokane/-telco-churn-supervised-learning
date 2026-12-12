# Summary Report

**Business problem and dataset**

A telecom company like Jio or Airtel keeps losing subscribers every month and cannot tell in advance who is about to leave. Winning a new customer costs much more than keeping an old one, so the aim of this project was to predict churn early and help the retention team pick the best model. I used the IBM Telco Customer Churn dataset, which has 7,043 customers and 21 columns. About 26.5% of the customers churned, so the data is imbalanced.

**Preprocessing and class imbalance**

I dropped the customerID column. Eleven rows had a blank TotalCharges value. All of them were brand-new customers with zero tenure, so I filled them with 0. I then created three new features: tenure_group, num_services and AutoPay. Yes/No columns were changed to 1/0, Contract, InternetService and PaymentMethod were one-hot encoded, and tenure_group was label encoded in its natural order. The numeric columns were scaled with StandardScaler.

After the train-test split (80/20), I applied SMOTE only on the training data, which raised the churn class from 1,496 to 4,138 rows to match the non-churners. The test set was left untouched. For the Decision Tree, I also used the original data with class_weight='balanced' as a second way to handle the imbalance.

**Which model I recommend**

I compared KNN, Naive Bayes, SVM and Decision Tree on the same test set. I focused on Recall for churners, because missing a real churner costs more than wasting a retention call. The Decision Tree (max depth 6, class_weight='balanced') gave the highest Recall at about 0.84, with Naive Bayes very close behind. KNN reached about 0.83 and SVM was lowest at about 0.77. I recommend the Decision Tree because it catches the most churners, is fast, and is easy to explain to the retention team. Its weakness is Precision, which is only about 0.49, so around half of the customers it flags would not actually leave.

**Top 3 churn signals and what the team should do**

First, contract type. Month-to-month customers churn the most, and two-year customers churn the least, so the team can offer discounts to move people onto longer contracts. Second, tenure. Churn is highest in the first year (about 47%) and keeps falling the longer a customer stays, so early follow-up calls and welcome offers would help. Third, monthly charges. Churners pay more per month than customers who stay, so customers on high bills should be checked for better-value plans.

When I looked at the customers the model missed, they usually had longer tenure, lower bills and safer contracts. So the model struggles with churners who look loyal.

**What I would do next**

I would add usage data such as data consumption, recharge gaps and complaints, since these may help catch churners who look loyal. I would also try models like Random Forest, and later turn the saved pipeline into a real-time scoring service.
