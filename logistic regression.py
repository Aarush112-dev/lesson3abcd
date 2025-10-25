import pandas as pd
import numpy as np

data = pd.read_csv("Lesson 3 - Logistic Regression\Titanic.csv")
data["Age"].fillna(data["Age"].mean(),inplace=True)
data["Embarked"].fillna(data["Embarked"].mode(), inplace=True)
data["travelalone"] = np.where((data["SibSp"] + data["Parch"]) > 0,0,1) # combines columns, greater than 0 = travelling alone, less than 0 = travelling with family
data.drop(["PassengerId","Cabin","Name","SibSp","Parch","Ticket"],axis=1,inplace=True) #1 is columns, 0 is rows
print(data.info())

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
data["Sex"] = le.fit_transform(data["Sex"]) #changes data into int and float
data["Embarked"] = le.fit_transform(data["Embarked"])

x = data[["Pclass", "Sex", "Age", "Fare", "Embarked", "travelalone"]]
y = data["Survived"]



from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=5) 


from sklearn.linear_model import LogisticRegression
lr = LogisticRegression()
lr.fit(x_train, y_train)
y_pred = lr.predict(x_test)

from sklearn.metrics import mean_squared_error 

mse = mean_squared_error(y_test,y_pred)
print(mse)
print(np.sqrt(mse))

from sklearn.metrics import confusion_matrix,classification_report
import seaborn as sns
import matplotlib.pyplot as plt

matrix = confusion_matrix(y_test,y_pred)
sns.heatmap(matrix,annot=True,fmt="d") #annot - annotations, fmt="d" - brings decimal points
plt.title("Confusion matrix")
plt.xlabel("Prediction")
plt.ylabel("Actual")
plt.show()

print(classification_report(y_test,y_pred))






