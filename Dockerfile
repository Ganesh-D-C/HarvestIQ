
FROM eclipse-temurin:17-jdk AS build

WORKDIR /app

COPY . .

RUN apt-get update \
    && apt-get install -y maven \
    && mvn -B clean package -DskipTests \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

FROM eclipse-temurin:17-jre

WORKDIR /app

COPY --from=build /app/target/harvestiq-1.0.0.jar app.jar
COPY --from=build /app/models ./models
COPY --from=build /app/data ./data

EXPOSE 10000

ENTRYPOINT ["sh", "-c", "java -Dserver.port=${PORT:-10000} -jar app.jar"]
