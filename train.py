import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from data import FEATURES, TARGET, load_data

df = load_data()
days = sorted(df["DATE"].unique())
# test set = last 7 days
test_days = days[-7:]
train_days = days[:-7]

df_test = df[df["DATE"].isin(test_days)]
df_train = df[df["DATE"].isin(train_days)]

# for better training we dont have to train on sets where thhere is no sun <-> the model will not have to learn over them too
df_test = df_test[df_test["IRRADIATION"] > 0]
df_train = df_train[df_train["IRRADIATION"] > 0]

model = LinearRegression()
model.fit(df_train[FEATURES], df_train[TARGET])

# predict on the test days
pred = model.predict(df_test[FEATURES])

# average error compared to the real power
mae = mean_absolute_error(df_test[TARGET], pred)


prediction_visualisation = pd.DataFrame(
    {
        "TIME": df_test["DATE_TIME"].values,
        "REAL": df_test[TARGET].values,
        "PRED": pred,
    }
)

joblib.dump(model, "model.joblib")

print(prediction_visualisation)
print(mae)
