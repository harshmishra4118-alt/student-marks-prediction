import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

st.set_page_config(page_title="student marks Prediction",layout="centered")

st.title("student marks Prediction")
st.write("this app predicts student marks based on the number of hours studied.")

df=pd.read_csv("marks.csv")

x= df[["study_hours"]]
y=df["marks"]

x_train, x_test, y_train, y_test= train_test_split(x,y,test_size=0.2,random_state=42)


model= LinearRegression()
model.fit(x_train,y_train)


pred = model.predict(x_test)

score=r2_score(y_test,pred)

with st.container(border=True):
    st.subheader("student marks Prediction")
    hours=st.number_input("enter the number of hours studied:",min_value=0.0,max_value=24.0,step=0.5)


    if st.button("predict marks"):
        Prediction=model.predict([[hours]])

        st.success(f"Predicted marks:{Prediction[0]:2f}")
        st.info(f"model accuracy score:{score:.4f}")

        fig,ax=plt.subplots(figsize=(6,3))

        ax.scatter(x,y, color='blue',label='student Data',s=80)
        ax.plot(x,model.predict(x),color='red',label='Regression Line',linewidth=1)

        ax.set_title("study hours vs marks")
        ax.set_ylabel("marks")
        ax.set_xlabel("study hours")
        ax.legend()

        st.pyplot(fig)