# Numbered booking examples

These are synthetic booking scenarios for trying the classifier. They have no known outcomes and are separate from the training, validation, and test data.

From the Project folder:

```powershell
.\.venv\Scripts\python.exe main.py predict-examples
.\.venv\Scripts\python.exe main.py predict --example 01
.\.venv\Scripts\python.exe main.py predict --example 01 --model random_forest
.\.venv\Scripts\python.exe main.py predict --input .\examples\bookings\booking_01.json
```

`predict-examples` shows the tuned CatBoost and Random Forest predictions for all 20 bookings in one table. Both probability columns estimate cancellation.

| Example | Market segment | Scenario |
|---|---|---|
| [01](booking_01.json) | Direct | Same-day solo business stay |
| [02](booking_02.json) | Direct | Couple booking a summer weekend with parking |
| [03](booking_03.json) | Direct | Returning guest with five previous stays |
| [04](booking_04.json) | Direct | Family booking ahead with optional fields omitted |
| [05](booking_05.json) | Corporate | Short-notice one-night business trip |
| [06](booking_06.json) | Corporate | Contract guest with previous completed stays |
| [07](booking_07.json) | Corporate | Conference trip booked early with prior cancellations |
| [08](booking_08.json) | Corporate | Domestic business stay with company unspecified |
| [09](booking_09.json) | Online TA | Summer reservation placed several months ahead |
| [10](booking_10.json) | Online TA | Family traveling with two children |
| [11](booking_11.json) | Online TA | Last-minute solo traveler from abroad |
| [12](booking_12.json) | Online TA | Long-lead reservation with a cancellation history and null children |
| [13](booking_13.json) | Offline TA/TO | Travel agency weekend package |
| [14](booking_14.json) | Offline TA/TO | International week-long holiday |
| [15](booking_15.json) | Offline TA/TO | Tour package with two prior cancellations |
| [16](booking_16.json) | Offline TA/TO | One-night agency booking with country omitted |
| [17](booking_17.json) | Groups | Conference room block booked eight months ahead |
| [18](booking_18.json) | Groups | Weekend group room with a child and a special request |
| [19](booking_19.json) | Groups | Short-lead group booking for a solo guest |
| [20](booking_20.json) | Groups | Group booking with prior cancellations and no optional identifiers |
