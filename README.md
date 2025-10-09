Here are some insight that explore by following your guidance:
Step 2: The Macro View (The Forest):
Trend: the business is growing overtime.
Seasonality: the sales are peaked around Nov and Dec
The last two year there is another small peak at around May and June, which did not happen in the first year (our dataset have there year in total)
Anomalies: There are some, but I am not sure if it is holiday, promotion or data errors, since I do not have that infomation
Question 2: What does the distribution of weekly sales look like?
It is  heavily skewed, with a massive number of weeks having low or zero sales. This is typical for retail.
Question 3: Which product/store groups drive the most sales?
There are group of DepartmentGroup, StoreFormat and ProductGroup that account for an majority of sales.
Question 4: Do different groups have different seasonal patterns?
Yes, but there are some trends that most product follow
Question 5: What do individual sales patterns look like?
This one is more nuaced
- Since its retail's data, it is quite lumpy.
- For the high one there are two most common trend: some of the sales has increasing by a lot in the past year, few months or weeks. So it has exceed the confidence level at lag2, 3, 4 or even 5 and 6. Another trend is seasonal with lag 1, maybe 2 and lag 52 some minorlity has lag 26.
- For the medium one, it appear the same with less preq since I already to see many more random sales with no lag exceed
- For the low, most of them has no lag exceed

I skip 6 on purpose, 

Do you think there are any other EDA I can do, And why did you recommend to calculate rolling mean and std for 4 weeks

