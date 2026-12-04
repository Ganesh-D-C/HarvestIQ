FROM eclipse-temurin:17-jdk AS build
WORKDIR /app
COPY . .
RUN apt-get update && apt-get install -y maven && mvn -B clean package -DskipTests

FROM eclipse-temurin:17-jre
WORKDIR /app
COPY --from=build /app/target/harvestiq-1.0.0.jar app.jar
COPY --from=build /app/models ./models
COPY --from=build /app/data ./data
EXPOSE 8080
ENTRYPOINT ["java","-jar","app.jar"]
