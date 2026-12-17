import pandas as pd

# load data
gen = pd.read_csv("data/Plant_1_Generation_Data.csv")
weather = pd.read_csv("data/Plant_1_Weather_Sensor_Data.csv")

# parse dates to datetime objects
gen["DATE_TIME"] = pd.to_datetime(gen["DATE_TIME"], format="%d-%m-%Y %H:%M")
weather["DATE_TIME"] = pd.to_datetime(weather["DATE_TIME"], format="%Y-%m-%d %H:%M:%S")

# there are 22 inverters, we have to sum them in order to get the total plant power for every 15 min
plant = gen.groupby("DATE_TIME")["AC_POWER"].sum().reset_index()

df = plant.merge(
    weather[["DATE_TIME", "IRRADIATION", "MODULE_TEMPERATURE"]],
    on="DATE_TIME",
)


print(df.shape)
print(df.head())


print(gen.shape)
print(plant.shape)
print(plant.head())
