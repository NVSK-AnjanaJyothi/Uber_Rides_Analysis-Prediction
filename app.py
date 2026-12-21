import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# ===============================
# 🚖 TITLE
# ===============================
st.title("🚖 Uber Data Analysis & Prediction App")

# ===============================
# 📌 SIDEBAR NAVIGATION
# ===============================
st.sidebar.title("Navigation")
option = st.sidebar.radio("Go to", ["Analysis", "Prediction"])

# ===============================
# 📂 FILE UPLOAD
# ===============================
uploaded_file = st.file_uploader("Upload Uber Dataset CSV", type="csv")

# ===============================
# 📊 MAIN LOGIC
# ===============================
if uploaded_file is not None:

    # ✅ Proper file loading
    uploaded_file.seek(0)
    df = pd.read_csv(uploaded_file, nrows=50000, encoding="utf-16")

    # ===============================
    # 🧹 PREPROCESSING (only if exists)
    # ===============================
    if 'Date/Time' in df.columns:
        df['Date/Time'] = pd.to_datetime(df['Date/Time'])
        df['Hour'] = df['Date/Time'].dt.hour
        df['Day'] = df['Date/Time'].dt.day
        df['Month'] = df['Date/Time'].dt.month
        df['DayOfWeek'] = df['Date/Time'].dt.day_name()

    # ===============================
    # 📊 ANALYSIS SECTION
    # ===============================
    if option == "Analysis":

        st.header("📊 Data Analysis")

        st.subheader("📄 Raw Data")
        st.write(df.head())

        # Sidebar Filter
        if 'Hour' in df.columns:
            st.sidebar.subheader("🔍 Filters")
            hour = st.sidebar.slider("Select Hour", 0, 23)
            filtered_df = df[df['Hour'] == hour]
            st.subheader(f"Filtered Data (Hour = {hour})")
            st.write(filtered_df)

        # ===============================
        # 💰 FARE PREDICTION (ML)
        # ===============================
        st.subheader("💰 Fare Prediction")

        required_cols = [
            'pickup_latitude','pickup_longitude',
            'dropoff_latitude','dropoff_longitude',
            'passenger_count','fare_amount'
        ]

        if all(col in df.columns for col in required_cols):

            X = df[[
                'pickup_latitude','pickup_longitude',
                'dropoff_latitude','dropoff_longitude',
                'passenger_count'
            ]]
            y = df['fare_amount']

            model = LinearRegression()
            model.fit(X, y)

            pl = st.number_input("Pickup Latitude")
            plo = st.number_input("Pickup Longitude")
            dl = st.number_input("Dropoff Latitude")
            dlo = st.number_input("Dropoff Longitude")
            pc = st.number_input("Passenger Count", 1, 6)

            if st.button("Predict Fare"):
                pred = model.predict([[pl, plo, dl, dlo, pc]])
                st.success(f"Estimated Fare: ${pred[0]:.2f}")

        else:
            st.warning("⚠️ Fare prediction requires taxi dataset with fare columns")

        # ===============================
        # 🔹 NORMAL GRAPHS (Seaborn)
        # ===============================
        if 'Hour' in df.columns:
            st.subheader("⏰ Pickups by Hour (Seaborn)")
            fig1, ax1 = plt.subplots()
            sns.countplot(x='Hour', data=df, ax=ax1)
            st.pyplot(fig1)

        if 'Day' in df.columns:
            st.subheader("📅 Pickups by Day (Seaborn)")
            fig2, ax2 = plt.subplots()
            sns.countplot(x='Day', data=df, ax=ax2)
            st.pyplot(fig2)

        if 'DayOfWeek' in df.columns:
            st.subheader("📆 Pickups by Weekday (Seaborn)")
            fig3, ax3 = plt.subplots()
            sns.countplot(
                x='DayOfWeek',
                data=df,
                order=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'],
                ax=ax3
            )
            st.pyplot(fig3)

        # Heatmap
        if 'DayOfWeek' in df.columns and 'Hour' in df.columns:
            st.subheader("🔥 Heatmap (Seaborn)")
            heatmap_data = df.groupby(['DayOfWeek', 'Hour']).size().unstack()
            fig4, ax4 = plt.subplots()
            sns.heatmap(heatmap_data, ax=ax4)
            st.pyplot(fig4)

        # Map
        if 'Lat' in df.columns and 'Lon' in df.columns:
            st.subheader("📍 Pickup Locations (Basic Map)")
            st.map(df[['Lat', 'Lon']].sample(2000))

        st.divider()

        # ===============================
        # ⚡ INTERACTIVE DASHBOARD
        # ===============================
        st.header("⚡ Interactive Dashboard")

        if 'Hour' in df.columns:
            st.subheader("⏰ Pickups by Hour (Interactive)")
            hour_data = df['Hour'].value_counts().sort_index()
            fig5 = px.bar(x=hour_data.index, y=hour_data.values)
            st.plotly_chart(fig5)

        if 'Day' in df.columns:
            st.subheader("📅 Pickups by Day (Interactive)")
            day_data = df['Day'].value_counts().sort_index()
            fig6 = px.bar(x=day_data.index, y=day_data.values)
            st.plotly_chart(fig6)

        if 'DayOfWeek' in df.columns:
            st.subheader("📆 Pickups by Weekday (Interactive)")
            weekday_data = df['DayOfWeek'].value_counts()
            fig7 = px.bar(x=weekday_data.index, y=weekday_data.values)
            st.plotly_chart(fig7)

        if 'DayOfWeek' in df.columns and 'Hour' in df.columns:
            st.subheader("🔥 Heatmap (Interactive)")
            heatmap_data2 = df.groupby(['DayOfWeek', 'Hour']).size().reset_index(name='count')
            fig8 = px.density_heatmap(
                heatmap_data2,
                x='Hour',
                y='DayOfWeek',
                z='count'
            )
            st.plotly_chart(fig8)

        if 'Lat' in df.columns and 'Lon' in df.columns:
            st.subheader("📍 Pickup Locations (Interactive Map)")
            fig9 = px.scatter_mapbox(
                df.sample(2000),
                lat="Lat",
                lon="Lon",
                zoom=10,
                height=500
            )
            fig9.update_layout(mapbox_style="open-street-map")
            st.plotly_chart(fig9)

    # ===============================
    # 🔮 PREDICTION SECTION
    # ===============================
    elif option == "Prediction":

        st.header("🔮 Prediction Section")

        # ===============================
        # 📌 SUB NAVIGATION
        # ===============================
        sub_option = st.radio("Choose Prediction Type", ["Ride Demand", "Smart Fare Prediction"])

        # ===============================
        # 🚀 FEATURE ENGINEERING
        # ===============================
        if 'Date/Time' in df.columns:
            df['pickup_hour'] = df['Date/Time'].dt.hour
            df['day_of_week'] = df['Date/Time'].dt.weekday
            df['is_night'] = df['pickup_hour'].apply(lambda x: 1 if x >= 20 or x <= 6 else 0)

        if all(col in df.columns for col in ['pickup_latitude','pickup_longitude','dropoff_latitude','dropoff_longitude']):
            df['distance'] = ((df['pickup_latitude'] - df['dropoff_latitude'])**2 + 
                              (df['pickup_longitude'] - df['dropoff_longitude'])**2) ** 0.5

        # ===============================
        # 🔮 RIDE DEMAND
        # ===============================
        if sub_option == "Ride Demand":

            if 'Date/Time' in df.columns:
                try:
                    from prophet import Prophet

                    daily_rides = df.groupby(df['Date/Time'].dt.date).size().reset_index(name='ride_count')
                    daily_rides.columns = ['ds', 'y']

                    model = Prophet()
                    model.fit(daily_rides.tail(100))

                    days = st.slider("Select Days to Predict", 1, 30)

                    future = model.make_future_dataframe(periods=days)
                    forecast = model.predict(future)

                    st.subheader("📈 Prediction Output")
                    st.write(forecast[['ds', 'yhat']].tail())

                    fig10 = model.plot(forecast)
                    st.pyplot(fig10)

                except:
                    st.warning("⚠️ Install Prophet: python -m pip install prophet")

            else:
                st.warning("Dataset must contain Date/Time column")

        # ===============================
        # 💰 SMART FARE PREDICTION
        # ===============================
        elif sub_option == "Smart Fare Prediction":

            st.subheader("💰 Smart Fare Prediction")

            required_cols = [
            'pickup_latitude','pickup_longitude',
            'dropoff_latitude','dropoff_longitude',
            'passenger_count','fare_amount'
            ]

            if all(col in df.columns for col in required_cols):

                features = [
                'pickup_latitude','pickup_longitude',
                'dropoff_latitude','dropoff_longitude',
                'passenger_count',
                'distance',
                'pickup_hour',
                'is_night',
                'day_of_week'
                ]

                X = df[features]
                y = df['fare_amount']

                model = LinearRegression()
                model.fit(X, y)

                st.markdown("### Enter Trip Details")

    # ===============================
    # 📍 OPTIONAL LOCATION INPUT
    # ===============================
                use_coords = st.checkbox("Use Coordinates (Optional)")

                if use_coords:
                    pl = st.number_input("Pickup Latitude", value=40.7)
                    plo = st.number_input("Pickup Longitude", value=-73.9)
                    dl = st.number_input("Dropoff Latitude", value=40.8)
                    dlo = st.number_input("Dropoff Longitude", value=-73.95)

                    distance = ((pl - dl)**2 + (plo - dlo)**2) ** 0.5

                else:
                    st.info("Enter approximate trip distance")
                    distance = st.number_input("Distance (approx)", min_value=0.0)
                    pl = plo = dl = dlo = 0

       

    # ===============================
    # OTHER INPUTS (UNCHANGED)
    # ===============================
                pc = st.number_input("Passenger Count", 1, 6)
                hour = st.slider("Pickup Hour", 0, 23)

    # 🔥 EXACTLY SAME AS BEFORE (no change)
                day_of_week = st.selectbox("Day of Week (0=Mon)", list(range(7)))

                is_night = 1 if hour >= 20 or hour <= 6 else 0

                if st.button("Predict Smart Fare"):

                    pred = model.predict([[pl, plo, dl, dlo, pc, distance, hour, is_night, day_of_week]])

                    st.success(f"Estimated Fare: ${pred[0]:.2f}")

            else:
                st.warning("Dataset not suitable for Smart Fare Prediction")