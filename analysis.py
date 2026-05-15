import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

data = pd.read_csv("data.csv")

print("Face Biometric Recognition Dataset")
print(data)

data["RecognitionStatus"] = data["ActualIdentity"] == data["PredictedIdentity"]

accuracy = accuracy_score(
data["ActualIdentity"],
data["PredictedIdentity"]
)

print("\nRecognition Accuracy:")
print(round(accuracy*100,2),"%")

data.to_csv("recognition_result.csv",index=False)

plt.bar(data["SampleID"],data["SimilarityScore"])
plt.title("Face Recognition Similarity Score")
plt.xlabel("Sample ID")
plt.ylabel("Similarity Score")
plt.savefig("similarity_score_chart.png")
plt.show()