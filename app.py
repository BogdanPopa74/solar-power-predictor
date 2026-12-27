import joblib
import pandas as pd
import requests
import streamlit as st

from data import FEATURES

st.title("Solar Power Prediction")
st.write("Estimated production for tomorrow, based on the real weather forecast.")

# coordinates of the location (default: Iasi)
latitude = st.number_input("Latitude", value=47.16)
longitude = st.number_input("Longitude", value=27.59)

# we want the forecast only for tomorrow
tomorrow = pd.Timestamp.today().date() + pd.Timedelta(days=1)

# load the model and make a request to the weather API for tomorrow
url = f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&hourly=shortwave_radiation,temperature_2m&start_date={tomorrow}&end_date={tomorrow}&timezone=Europe/Bucharest"
model = joblib.load("model.joblib")
data = requests.get(url).json()
weather_data = pd.DataFrame(data["hourly"])

# parse the weather data into the features the model was trained on
weather_data["time"] = pd.to_datetime(weather_data["time"])
weather_data["HOUR"] = weather_data["time"].dt.hour

# temp from API to the dataframe. Both are in celsius so we dont need to convert them
weather_data["AMBIENT_TEMPERATURE"] = weather_data["temperature_2m"]

# api gives irradiation in W/m2, we need it in kW/m2
weather_data["IRRADIATION"] = weather_data["shortwave_radiation"] / 1000

# module temp with the classic formula from the solar industry
weather_data["MODULE_TEMPERATURE"] = weather_data["AMBIENT_TEMPERATURE"] + (
    weather_data["shortwave_radiation"] * 0.03
)

# predict the power for every hour of tomorrow
weather_data["PRED_KW"] = model.predict(weather_data[FEATURES])

# power can not be negative and there is no production without sun
weather_data["PRED_KW"] = weather_data["PRED_KW"].clip(lower=0)
weather_data.loc[weather_data["IRRADIATION"] == 0, "PRED_KW"] = 0

# every row is 1 hour, so the sum of kW is the energy in kWh
total_mwh = weather_data["PRED_KW"].sum() / 1000

st.metric(f"Total energy for {tomorrow}", f"{total_mwh:.1f} MWh")

# chart with the power for every hour
st.subheader("Power every hour (kW)")
st.line_chart(weather_data.set_index("time")["PRED_KW"])

# table with the weather and the prediction
st.subheader("Hourly forecast")
st.dataframe(
    weather_data[["time", "temperature_2m", "shortwave_radiation", "PRED_KW"]].round({"PRED_KW": 1})
)
