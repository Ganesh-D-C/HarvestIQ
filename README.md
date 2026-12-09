# HarvestIQ - Java Spring Boot Edition

HarvestIQ uses Java 17, Spring Boot, Thymeleaf, CSV data, and ONNX Runtime. The Java project includes the dashboard, crop prediction interface, financial calculators, agricultural analytics, and model evaluation pages.

## Run locally

Open the `HarvestIQ` folder (the one containing `pom.xml`) in VS Code. With the
Extension Pack for Java installed and JDK 17 selected, choose **HarvestIQ
(Spring Boot)** in Run and Debug and press F5. The launch configuration sets the
project directory as the working directory so the packaged model and dataset
are found.

Alternatively, run from this directory in PowerShell:

```powershell
mvn spring-boot:run
```

Open `http://localhost:8080`.

For a packaged JAR:

```powershell
mvn clean package
java -jar target\harvestiq-1.0.0.jar
```

## Model and feature status

The Java service loads the packaged crop-yield ONNX model and its feature metadata:

- `models/crop_yield_model_kaggle.onnx`
- `models/crop_yield_model_metadata.json`

Inference runs without Python, but it has not passed parity validation: a packaged holdout sample predicts `1.1329` in the reference CSV while the Java ONNX path produces `0.7400`. Prediction responses disclose this and should be treated as experimental until preprocessing/model parity is resolved. Individual SHAP contributions are not present in the ONNX export; the app only exposes the packaged global feature-importance data.

Disease model files are present as Keras archives, but no Java-loadable disease model, inference endpoint, or image-upload page is currently integrated. Disease predictions are therefore not available.

## Deployment

The included Dockerfile builds and runs the Spring Boot JAR. Set `PORT` to the deployment platform port if required. The Python reference directory supplied for migration (`C:\HarvestIQ`) was not available during this work; the Java project artifacts were used as the available reference.
