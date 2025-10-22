import os


os.system("python house_analysis.py")

print(" Trening modela")
os.system("python house_train.py")

print(" Predikcija cena")
os.system("python house_predict.py")


