import tkinter as tk
import numpy as np
import pandas as pd
from PIL import Image, ImageTk
import library as lib 
import random as rand


path='../saved_models/model1.pkl'
model=lib.Model.load(path)

data=pd.read_csv('../Dataset/mnist_test.csv')
data=np.array(data)
test_y=data[:,0]
test_x=data[:,1:]

def getIndex():
    index=rand.randint(1,10000)
    return index

def preprocess_data(sample):
    ans=sample/255.
    return ans


def display_image(sample):
    img=sample.reshape(28,28)

    img = Image.fromarray(img.astype(np.uint8))
    img = img.resize((200, 200)) 
    img_tk = ImageTk.PhotoImage(img)
    image_label.configure(image=img_tk)
    image_label.image = img_tk


def predict_class(index):
    sample = test_x[index]
    display_image(sample)
    sample=preprocess_data(sample)
    sample=sample.reshape(1,-1)
    prediction = model.predict(sample,training=False)
    prediction=np.argmax(prediction,axis=1)
    output_label.config(text=f"Predicted class: {prediction}")



root = tk.Tk()
root.title("Handwritten Digit Recognition")
window_width = 400
window_height = 400
root.geometry(f"{window_width}x{window_height}")  
button_width = 0.5 * window_width
button_height = 0.05 * window_height
click_button = tk.Button(root, text="Click here", command=lambda: predict_class(getIndex()))
click_button.place(relx=0.5, rely=0.15, anchor="center", width=button_width, height=button_height)
image_label = tk.Label(root)
image_label.place(relx=0.5, rely=0.5, anchor="center", width=button_width+200, height=button_height+200)
output_label = tk.Label(root, text="")
output_label.place(relx=0.5, rely=0.9, anchor="center")  
root.mainloop()

