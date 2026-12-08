import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report



model = MultinomialNB()
data = pd.read_csv("emails.csv")

print(data.shape)
print(data.head())

x=data.drop(columns = ["Email No.",'Prediction'])
y = data["Prediction"]

print(x.head())
print(y.head())

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=45)

model.fit(x_train,y_train)
y_pred = model.predict(x_test)

accuracy = accuracy_score(y_test,y_pred)
cf_report = classification_report(y_test,y_pred)

print("Accuracy:", accuracy)
print(cf_report)

mail = input("Enter the email content: ")
words = mail.lower().split()

email = pd.DataFrame(0,columns = x.columns,index=[0])
for w in words:
    if w in email.columns:
        email[w] +=1
prediction = model.predict(email)

if prediction[0] == 1:
    print("it is spam")
else:
    print("it is not a spam")