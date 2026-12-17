import pandas as pd


def load_data():
    # load data
    gen = pd.read_csv("data/Plant_1_Generation_Data.csv")
    weather = pd.read_csv("data/Plant_1_Weather_Sensor_Data.csv")

    # parse dates to datetime objects
    gen["DATE_TIME"] = pd.to_datetime(gen["DATE_TIME"], format="%d-%m-%Y %H:%M")
    weather["DATE_TIME"] = pd.to_datetime(weather["DATE_TIME"], format="%Y-%m-%d %H:%M:%S")

    # there are 22 inverters, we have to sum them in order to get the total plant power for every 15 min
    plant = gen.groupby("DATE_TIME")["AC_POWER"].sum().reset_index()

    # join power + weather on one single dataframe that contains the feature we actually need
    df = plant.merge(
        weather[["DATE_TIME", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]],
        on="DATE_TIME",
    )

    # if a sensor is not working, we will have NaN values in the dataframe -> we dont need them
    df = df.dropna()

    # sort by time
    df = df.sort_values("DATE_TIME")

    # extract hour and date from datetime as 2 separate features
    df["HOUR"] = df["DATE_TIME"].dt.hour + df["DATE_TIME"].dt.minute / 60
    df["DATE"] = df["DATE_TIME"].dt.date

    return df


# model inputs
FEATURES = ["HOUR", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]

# what we predict
TARGET = "AC_POWER"
