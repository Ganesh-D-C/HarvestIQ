package com.harvestiq;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVRecord;
import org.springframework.stereotype.Service;

import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

@Service
public class DataService {
    private final Set<String> states = new TreeSet<>();
    private final Set<String> crops = new TreeSet<>();
    private final Set<String> seasons = new TreeSet<>();
    private final Map<String, Set<String>> districtsByState = new HashMap<>();
    private final Map<String, Average> cropAvg = new HashMap<>();
    private final Map<String, Average> stateCropAvg = new HashMap<>();
    private final Map<String, Long> cropCounts = new HashMap<>();
    private final Map<String, Long> seasonCounts = new HashMap<>();
    private final Map<String, Double> stateProduction = new HashMap<>();
    private final Map<String, Aggregate> cropAggregates = new HashMap<>();
    private final Map<String, Aggregate> stateAggregates = new HashMap<>();
    private final Map<String, Aggregate> seasonAggregates = new HashMap<>();
    private final Map<Integer, Aggregate> yearlyAggregates = new HashMap<>();
    private final List<Map<String,Object>> yearOptions = new ArrayList<>();
    private final SortedSet<Integer> years = new TreeSet<>();
    private int recordCount;
    private int firstYear = Integer.MAX_VALUE;
    private int lastYear = Integer.MIN_VALUE;
    private long tonnesRecordCount;
    private double totalArea;
    private double totalProduction;
    private double totalYield;

    public DataService() throws Exception {
        Path path = Path.of("data/processed/cleaned_kaggle_crop_data.csv");
        try (Reader reader = Files.newBufferedReader(path, StandardCharsets.UTF_8);
             CSVParser parser = CSVFormat.DEFAULT.builder().setHeader().setSkipHeaderRecord(true).build().parse(reader)) {
            for (CSVRecord row : parser) {
                recordCount++;
                String state = row.get("State");
                String district = row.get("District");
                String crop = row.get("Crop");
                String season = row.get("Season");
                String yearValue = row.get("Year");
                String yieldValue = row.get("Yield");
                int year = (int) parse(yearValue);
                double yield = parse(yieldValue);
                double area = parse(row.get("Area"));
                double production = parse(row.get("Production"));

                states.add(state);
                crops.add(crop);
                seasons.add(season);
                districtsByState.computeIfAbsent(state, k -> new TreeSet<>()).add(district);
                cropCounts.merge(crop, 1L, Long::sum);
                seasonCounts.merge(season, 1L, Long::sum);
                totalArea += area;
                firstYear = Math.min(firstYear, year);
                lastYear = Math.max(lastYear, year);
                years.add(year);

                try {
                    double numericYield = Double.parseDouble(yieldValue);
                    cropAvg.computeIfAbsent(crop, k -> new Average()).add(numericYield);
                    stateCropAvg.computeIfAbsent(state + "\u001F" + crop, k -> new Average()).add(numericYield);
                } catch (NumberFormatException ignored) {
                }

                if ("Tonnes".equals(row.get("Production Units"))) {
                    tonnesRecordCount++;
                    totalProduction += production;
                    totalYield += yield;
                    stateProduction.merge(state, production, Double::sum);
                    cropAggregates.computeIfAbsent(crop, k -> new Aggregate()).add(yield, area, production);
                    stateAggregates.computeIfAbsent(state, k -> new Aggregate()).add(yield, area, production);
                    seasonAggregates.computeIfAbsent(season, k -> new Aggregate()).add(yield, area, production);
                    yearlyAggregates.computeIfAbsent(year, k -> new Aggregate()).add(yield, area, production);
                }
            }
        }

        for (Integer year : years) {
            yearOptions.add(Map.of("value", year, "label", String.valueOf(year)));
        }
        if (recordCount == 0) {
            firstYear = 0;
            lastYear = 0;
        }
    }

    public int recordCount() { return recordCount; }
    public List<String> states() { return new ArrayList<>(states); }
    public List<String> crops() { return new ArrayList<>(crops); }
    public List<String> seasons() { return new ArrayList<>(seasons); }
    public List<Map<String,Object>> yearOptions() { return yearOptions; }
    public List<String> districts(String state) {
        Set<String> values = districtsByState.get(state);
        return values == null ? List.of() : new ArrayList<>(values);
    }
    public Double cropAverage(String crop) {
        Average average = cropAvg.get(crop);
        return average == null ? null : average.value();
    }
    public Double stateCropAverage(String state, String crop) {
        Average average = stateCropAvg.get(state + "\u001F" + crop);
        return average == null ? null : average.value();
    }
    public boolean validState(String value) { return states.contains(value); }
    public boolean validCrop(String value) { return crops.contains(value); }
    public boolean validSeason(String value) { return seasons.contains(value); }
    public boolean validDistrict(String state, String district) {
        Set<String> values = districtsByState.get(state);
        return values != null && values.contains(district);
    }

    public List<Map<String,Object>> csvRows(String path, String... numericColumns) throws Exception {
        List<Map<String,Object>> output = new ArrayList<>();
        try (Reader reader = Files.newBufferedReader(Path.of(path), StandardCharsets.UTF_8);
             CSVParser parser = CSVFormat.DEFAULT.builder().setHeader().setSkipHeaderRecord(true).build().parse(reader)) {
            for (CSVRecord row : parser) {
                Map<String,Object> map = new LinkedHashMap<>();
                parser.getHeaderNames().forEach(header -> {
                    String value = row.get(header);
                    boolean requestedNumeric = Arrays.asList(numericColumns).contains(header);
                    if (requestedNumeric) {
                        map.put(header, parseCsvNumber(value));
                    } else {
                        try {
                            map.put(header, Double.parseDouble(value));
                        } catch (Exception e) {
                            map.put(header, value);
                        }
                    }
                });
                output.add(map);
            }
        }
        return output;
    }

    public Map<String,Object> statistics() {
        long statesCount = states.size();
        long districtsCount = districtsByState.values().stream().mapToInt(Set::size).sum();
        String topCrop = cropCounts.entrySet().stream().max(Map.Entry.comparingByValue()).map(Map.Entry::getKey).orElse("N/A");
        String topSeason = seasonCounts.entrySet().stream().max(Map.Entry.comparingByValue()).map(Map.Entry::getKey).orElse("N/A");
        String topState = stateProduction.entrySet().stream().max(Map.Entry.comparingByValue()).map(Map.Entry::getKey).orElse("N/A");
        double avgYield = tonnesRecordCount == 0 ? 0 : totalYield / tonnesRecordCount;
        double seasonPct = recordCount == 0 ? 0 : seasonCounts.getOrDefault(topSeason,0L) * 100.0 / recordCount;
        Map<String,Object> result = new LinkedHashMap<>();
        result.put("records",recordCount()); result.put("states",(int)statesCount); result.put("districts",(int)districtsCount); result.put("crops",crops.size());
        result.put("first_year",firstYear); result.put("last_year",lastYear); result.put("total_area_ha",round(totalArea,2)); result.put("total_production_tonnes",round(totalProduction,2));
        result.put("avg_yield_tonnes_per_ha",round(avgYield,4)); result.put("top_crop",topCrop); result.put("top_state",topState);
        result.put("insights",List.of(
                topSeason + " is the largest recorded cropping season, accounting for " + round(seasonPct,1) + "% of all " + String.format("%,d",recordCount()) + " agricultural observations.",
                "For weight-based crops (Tonnes), " + topState + " leads cumulative recorded production, with an overall dataset average yield of " + String.format("%.2f",avgYield) + " tonnes/hectare.",
                "Coverage spans " + statesCount + " states/UTs, " + districtsCount + " districts, and " + crops.size() + " crop categories from " + firstYear + " to " + lastYear + "."));
        return result;
    }

    public Map<String,Object> analytics() {
        Map<String,Object> result = new LinkedHashMap<>();
        result.put("crop_comparison", aggregate(cropAggregates,"crop",12,false));
        result.put("state_comparison", aggregate(stateAggregates,"state",12,true));
        result.put("production_trends", trends());
        result.put("seasonal_analysis", aggregate(seasonAggregates,"season",Integer.MAX_VALUE,false));
        result.put("note","Aggregated from cleaned Kaggle crop production records (Tonnes-measured crops for yield/production comparisons).");
        return result;
    }

    private List<Map<String,Object>> aggregate(Map<String,Aggregate> groups, String key, int limit, boolean sortByProduction) {
        List<Map<String,Object>> result = new ArrayList<>();
        for (var entry: groups.entrySet()) {
            Aggregate aggregate=entry.getValue();
            Map<String,Object> m=new LinkedHashMap<>();
            m.put(key,entry.getKey()); m.put("records",aggregate.count); m.put("avg_yield",round(aggregate.averageYield(),3)); m.put("total_production",round(aggregate.production,2));
            if ("crop".equals(key)) m.put("unit","tonnes/hectare");
            if ("season".equals(key)) m.put("total_area",round(aggregate.area,2));
            result.add(m);
        }
        if (sortByProduction) {
            result.sort((a, b) -> Double.compare(NumberValue(b.get("total_production")), NumberValue(a.get("total_production"))));
        } else {
            result.sort((a, b) -> Integer.compare((Integer) b.get("records"), (Integer) a.get("records")));
        }
        return limit < result.size()?result.subList(0,limit):result;
    }

    private List<Map<String,Object>> trends() {
        List<Map<String,Object>> result=new ArrayList<>();
        yearlyAggregates.entrySet().stream().sorted(Map.Entry.comparingByKey()).forEach(e->{
            Aggregate aggregate=e.getValue();
            Map<String,Object> m=new LinkedHashMap<>();
            m.put("year",e.getKey()); m.put("records",aggregate.count); m.put("avg_yield",round(aggregate.averageYield(),3));
            m.put("total_area",round(aggregate.area,2)); m.put("total_production",round(aggregate.production,2)); result.add(m);
        });
        return result;
    }

    private double parse(String value){try{return Double.parseDouble(value);}catch(Exception e){return 0;}}
    private double NumberValue(Object value) {
        try { return Double.parseDouble(String.valueOf(value)); } catch (Exception e) { return 0; }
    }
    private Object parseCsvNumber(String value) {
        try {
            double number = Double.parseDouble(value);
            if (!Double.isFinite(number)) return 0.0;
            return number;
        } catch (Exception e) {
            return value;
        }
    }
    private double round(double value,int places){double scale=Math.pow(10,places);return Math.round(value*scale)/scale;}

    private static final class Average {
        private double sum;
        private long count;

        private void add(double value) {
            sum += value;
            count++;
        }

        private double value() {
            return count == 0 ? 0 : sum / count;
        }
    }

    private static final class Aggregate {
        private int count;
        private double yield;
        private double area;
        private double production;

        private void add(double yield, double area, double production) {
            count++;
            this.yield += yield;
            this.area += area;
            this.production += production;
        }

        private double averageYield() {
            return count == 0 ? 0 : yield / count;
        }
    }
}
