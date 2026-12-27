import joblib
import pandas as pd
import requests

from data import FEATURES

# load the model and make a request to the weather API in order to get the weather data for the next 2 days
tomorrow = pd.Timestamp.today().date() + pd.Timedelta(days=1)

url = f"https://api.open-meteo.com/v1/forecast?latitude=47.16&longitude=27.59&hourly=shortwave_radiation,temperature_2m&start_date={tomorrow}&end_date={tomorrow}&timezone=Europe/Bucharest"

model = joblib.load("model.joblib")

# request the weather data from the API
data = requests.get(url).json()
weather_data = pd.DataFrame(data["hourly"])

# we have to parse the weather data into a dataframe that contains the features we need for the model

# parse the weather data into the dataframe
weather_data["time"] = pd.to_datetime(weather_data["time"])
weather_data["HOUR"] = weather_data["time"].dt.hour

# temp from API to the dataframe. Both are in celcius so we dont neeed to convert them
weather_data["AMBIENT_TEMPERATURE"] = weather_data["temperature_2m"]

# api GIVES IRRADIATION IN W/m2, we need it in kW/m2
weather_data["IRRADIATION"] = weather_data["shortwave_radiation"] / 1000

# to get the module temp we will use a clasic formula for solar industry:
# module_temp = ambient_temp + (irradiation * 0.03)
weather_data["MODULE_TEMPERATURE"] = weather_data["AMBIENT_TEMPERATURE"] + (
    weather_data["shortwave_radiation"] * 0.03
)

weather_data = weather_data[["HOUR", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]]

print(weather_data)
