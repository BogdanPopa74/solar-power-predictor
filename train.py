import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# load data
gen = pd.read_csv("data/Plant_1_Generation_Data.csv")
weather = pd.read_csv("data/Plant_1_Weather_Sensor_Data.csv")

# parse dates (different formats)
gen["DATE_TIME"] = pd.to_datetime(gen["DATE_TIME"], format="%d-%m-%Y %H:%M")
weather["DATE_TIME"] = pd.to_datetime(weather["DATE_TIME"], format="%Y-%m-%d %H:%M:%S")

# sum inverters -> plant power
plant = gen.groupby("DATE_TIME")["AC_POWER"].sum().reset_index()

# join power + weather
df = plant.merge(
    weather[["DATE_TIME", "IRRADIATION", "MODULE_TEMPERATURE"]],
    on="DATE_TIME",
)


# kW -> MW
def kw_to_mw(kw):
    return kw / 1000


print(df)


# clean: no NaN, no night
df = df.dropna()
df = df[df["IRRADIATION"] > 0]
df = df.sort_values("DATE_TIME")

# inputs and output
features = ["IRRADIATION", "MODULE_TEMPERATURE"]
target = "AC_POWER"

# time split 80/20
split = int(len(df) * 0.8)
train = df.iloc[:split]
test = df.iloc[split:]

# train
model = LinearRegression()
model.fit(train[features], train[target])

# evaluate
pred = model.predict(test[features])
mae = mean_absolute_error(test[target], pred)

print("Rows train / test:", len(train), len(test))
print("Average AC power (test):", round(test[target].mean(), 1), "kW")
print("Average AC power (test):", round(round(test[target].mean(), 3) / 1000, 1), "MW")
print("MAE:", round(mae, 1), "kW")


# save model
joblib.dump(model, "model.joblib")
print("Model saved to model.joblib")
