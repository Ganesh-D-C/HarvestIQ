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
import java.util.stream.Collectors;

@Service
public class DataService {
    private final List<LinkedHashMap<String, String>> records = new ArrayList<>(345374);
    private final Set<String> states = new TreeSet<>();
    private final Set<String> crops = new TreeSet<>();
    private final Set<String> seasons = new TreeSet<>();
    private final Map<String, Set<String>> districtsByState = new HashMap<>();
    private final Map<String, Double> cropAvg = new HashMap<>();
    private final Map<String, Double> stateCropAvg = new HashMap<>();
    private final List<Map<String,Object>> yearOptions = new ArrayList<>();

    public DataService() throws Exception {
        Path path = Path.of("data/processed/cleaned_kaggle_crop_data.csv");
        try (Reader reader = Files.newBufferedReader(path, StandardCharsets.UTF_8);
             CSVParser parser = CSVFormat.DEFAULT.builder().setHeader().setSkipHeaderRecord(true).build().parse(reader)) {
            for (CSVRecord row : parser) {
                LinkedHashMap<String, String> record = new LinkedHashMap<>();
                parser.getHeaderNames().forEach(header -> record.put(header, row.get(header)));
                records.add(record);
                states.add(record.get("State"));
                crops.add(record.get("Crop"));
                seasons.add(record.get("Season"));
                districtsByState.computeIfAbsent(record.get("State"), k -> new TreeSet<>()).add(record.get("District"));
            }
        }
        Map<String, List<Double>> cropValues = new HashMap<>();
        Map<String, List<Double>> stateCropValues = new HashMap<>();
        for (Map<String, String> r : records) {
            try {
                double yield = Double.parseDouble(r.get("Yield"));
                cropValues.computeIfAbsent(r.get("Crop"), k -> new ArrayList<>()).add(yield);
                stateCropValues.computeIfAbsent(r.get("State") + "\u001F" + r.get("Crop"), k -> new ArrayList<>()).add(yield);
            } catch (Exception ignored) {}
        }
        cropValues.forEach((k,v) -> cropAvg.put(k, v.stream().mapToDouble(x -> x).average().orElse(0)));
        stateCropValues.forEach((k,v) -> stateCropAvg.put(k, v.stream().mapToDouble(x -> x).average().orElse(0)));
        SortedSet<Integer> years = records.stream()
                .map(r -> (int) parse(r.get("Year")))
                .collect(Collectors.toCollection(TreeSet::new));
        for (Integer year : years) {
            yearOptions.add(Map.of("value", year, "label", String.valueOf(year)));
        }
    }

    public int recordCount() { return records.size(); }
    public List<String> states() { return new ArrayList<>(states); }
    public List<String> crops() { return new ArrayList<>(crops); }
    public List<String> seasons() { return new ArrayList<>(seasons); }
    public List<Map<String,Object>> yearOptions() { return yearOptions; }
    public List<String> districts(String state) {
        Set<String> values = districtsByState.get(state);
        return values == null ? List.of() : new ArrayList<>(values);
    }
    public Double cropAverage(String crop) { return cropAvg.get(crop); }
    public Double stateCropAverage(String state, String crop) { return stateCropAvg.get(state + "\u001F" + crop); }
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
        double totalArea = records.stream().mapToDouble(r -> parse(r.get("Area"))).sum();
        List<Map<String,String>> tonnes = records.stream()
                .filter(r -> "Tonnes".equals(r.get("Production Units")))
                .collect(Collectors.toList());
        double totalProduction = tonnes.stream().mapToDouble(r -> parse(r.get("Production"))).sum();
        double avgYield = tonnes.stream().mapToDouble(r -> parse(r.get("Yield"))).average().orElse(0);
        Map<String,Long> cropCounts = records.stream().collect(Collectors.groupingBy(r -> r.get("Crop"), Collectors.counting()));
        Map<String,Long> seasonCounts = records.stream().collect(Collectors.groupingBy(r -> r.get("Season"), Collectors.counting()));
        Map<String,Double> stateProduction = tonnes.stream().collect(Collectors.groupingBy(r -> r.get("State"), Collectors.summingDouble(r -> parse(r.get("Production")))));
        String topCrop = cropCounts.entrySet().stream().max(Map.Entry.comparingByValue()).map(Map.Entry::getKey).orElse("N/A");
        String topSeason = seasonCounts.entrySet().stream().max(Map.Entry.comparingByValue()).map(Map.Entry::getKey).orElse("N/A");
        String topState = stateProduction.entrySet().stream().max(Map.Entry.comparingByValue()).map(Map.Entry::getKey).orElse("N/A");
        int firstYear = records.stream().mapToInt(r -> (int)parse(r.get("Year"))).min().orElse(0);
        int lastYear = records.stream().mapToInt(r -> (int)parse(r.get("Year"))).max().orElse(0);
        double seasonPct = records.isEmpty() ? 0 : seasonCounts.getOrDefault(topSeason,0L) * 100.0 / records.size();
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
        List<Map<String,String>> tonnes = records.stream().filter(r -> "Tonnes".equals(r.get("Production Units"))).collect(Collectors.toList());
        Map<String,Object> result = new LinkedHashMap<>();
        result.put("crop_comparison", aggregate(tonnes,"Crop",12));
        result.put("state_comparison", aggregate(tonnes,"State",12));
        result.put("production_trends", trends(tonnes));
        result.put("seasonal_analysis", aggregate(tonnes,"Season",Integer.MAX_VALUE));
        result.put("note","Aggregated from cleaned Kaggle crop production records (Tonnes-measured crops for yield/production comparisons).");
        return result;
    }

    private List<Map<String,Object>> aggregate(List<Map<String,String>> rows, String key, int limit) {
        Map<String,List<Map<String,String>>> groups = rows.stream().collect(Collectors.groupingBy(r -> r.get(key)));
        List<Map<String,Object>> result = new ArrayList<>();
        for (var entry: groups.entrySet()) {
            List<Map<String,String>> g=entry.getValue();
            double avg=g.stream().mapToDouble(r->parse(r.get("Yield"))).average().orElse(0);
            double prod=g.stream().mapToDouble(r->parse(r.get("Production"))).sum();
            double area=g.stream().mapToDouble(r->parse(r.get("Area"))).sum();
            Map<String,Object> m=new LinkedHashMap<>();
            m.put(key.toLowerCase(),entry.getKey()); m.put("records",g.size()); m.put("avg_yield",round(avg,3)); m.put("total_production",round(prod,2));
            if ("Crop".equals(key)) m.put("unit","tonnes/hectare");
            if ("Season".equals(key)) m.put("total_area",round(area,2));
            result.add(m);
        }
        if ("State".equals(key)) {
            result.sort((a, b) -> Double.compare(NumberValue(b.get("total_production")), NumberValue(a.get("total_production"))));
        } else {
            result.sort((a, b) -> Integer.compare((Integer) b.get("records"), (Integer) a.get("records")));
        }
        return limit < result.size()?result.subList(0,limit):result;
    }

    private List<Map<String,Object>> trends(List<Map<String,String>> rows) {
        Map<Integer,List<Map<String,String>>> groups=rows.stream().collect(Collectors.groupingBy(r->(int)parse(r.get("Year"))));
        List<Map<String,Object>> result=new ArrayList<>();
        groups.entrySet().stream().sorted(Map.Entry.comparingByKey()).forEach(e->{
            List<Map<String,String>> g=e.getValue();
            Map<String,Object> m=new LinkedHashMap<>();
            m.put("year",e.getKey()); m.put("records",g.size()); m.put("avg_yield",round(g.stream().mapToDouble(r->parse(r.get("Yield"))).average().orElse(0),3));
            m.put("total_area",round(g.stream().mapToDouble(r->parse(r.get("Area"))).sum(),2)); m.put("total_production",round(g.stream().mapToDouble(r->parse(r.get("Production"))).sum(),2)); result.add(m);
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
}
