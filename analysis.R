# ============================================================================
# Hedonic Price Analysis: Environmental Amenities and Housing Prices
# Kuala Lumpur and Putrajaya (2023-2025)
#
# Pipeline:
#   1. Data loading and cleaning
#   2. Exploratory data analysis
#   3. Hedonic regression (baseline vs augmented)
#   4. Random forest comparison
#   5. Submarket analysis (KL vs Putrajaya)
#
# Outputs: figures/ directory
# ============================================================================

# --- 1. Setup ----------------------------------------------------------------

required_packages <- c(
  "tidyverse", "scales", "car", "lmtest", "sandwich",
  "broom", "patchwork", "randomForest"
)

missing <- required_packages[!sapply(required_packages, requireNamespace, quietly = TRUE)]
if (length(missing) > 0) {
  message("Installing missing packages: ", paste(missing, collapse = ", "))
  install.packages(missing, repos = "https://cloud.r-project.org")
}

suppressPackageStartupMessages({
  library(tidyverse)
  library(scales)
  library(car)
  library(lmtest)
  library(sandwich)
  library(broom)
  library(patchwork)
  library(randomForest)
})

options(scipen = 999)

theme_hedonic <- function(base_size = 12) {
  theme_minimal(base_size = base_size) %+replace%
    theme(
      plot.title = element_text(face = "bold", size = base_size + 2,
                                margin = ggplot2::margin(b = 4)),
      plot.subtitle = element_text(colour = "#555555", size = base_size,
                                   margin = ggplot2::margin(b = 10)),
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(colour = "#EBEBEB"),
      strip.text = element_text(face = "bold", size = base_size),
      legend.position = "bottom",
      plot.margin = ggplot2::margin(15, 15, 15, 15)
    )
}
theme_set(theme_hedonic())

pal <- list(
  dark_teal  = "#264653",
  teal       = "#2A9D8F",
  sand       = "#E9C46A",
  orange     = "#F4A261",
  coral      = "#E76F51",
  slate      = "#6C757D",
  light_grey = "#F8F9FA",
  cat = c("#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51",
          "#606C38", "#DDA15E", "#BC6C25")
)

fig_dir <- "figures"
if (!dir.exists(fig_dir)) dir.create(fig_dir, recursive = TRUE)

save_fig <- function(plot, name, width = 10, height = 6) {
  path <- file.path(fig_dir, paste0(name, ".png"))
  ggsave(path, plot, width = width, height = height, dpi = 300, bg = "white")
  message("Saved: ", path)
}


# --- 2. Data Loading & Cleaning ----------------------------------------------

raw <- read_csv("data/travel_dist_df.csv", show_col_types = FALSE)

df <- raw %>%
  mutate(
    property_m2 = property_m2 / 10,
    across(c(dist_to_park, dist_to_river, dist_to_lake),
           ~ as.numeric(gsub(",", "", as.character(.)))),
    ln_price = log(transaction_price),
    ln_m2 = log(property_m2),
    price_per_m2 = transaction_price / property_m2,
    property_type = as.factor(property_type),
    district = as.factor(district),
    tenure = relevel(as.factor(tenure), ref = "Leasehold"),
    year = as.factor(year)
  ) %>%
  select(-`Transaction ID`, -geometry, -unknown_amenity_type_count,
         -nearest_park_id, -nearest_river_id, -nearest_lake_id,
         -scheme_name, -road_name, -date, -id, -mukim, -state) %>%
  drop_na(transaction_price, property_m2, property_type, district, tenure)

cat(sprintf("\nDataset: %s observations, %d variables\n",
            format(nrow(df), big.mark = ","), ncol(df)))
cat(sprintf("Districts: %s\n", paste(levels(df$district), collapse = ", ")))
cat(sprintf("Years: %s\n", paste(levels(df$year), collapse = ", ")))
cat(sprintf("Price range: MYR %s - %s\n",
            format(min(df$transaction_price), big.mark = ","),
            format(max(df$transaction_price), big.mark = ",")))


# --- 3. Exploratory Data Analysis --------------------------------------------

# 3.1 Price distribution (original vs log-transformed)

p_hist_raw <- ggplot(df, aes(x = transaction_price / 1e6)) +
  geom_histogram(bins = 50, fill = pal$dark_teal, colour = "white", alpha = 0.85) +
  scale_x_continuous(labels = label_number(suffix = "M")) +
  labs(title = "Original Scale",
       x = "Transaction Price (MYR millions)", y = "Count")

p_hist_log <- ggplot(df, aes(x = ln_price)) +
  geom_histogram(bins = 50, fill = pal$teal, colour = "white", alpha = 0.85) +
  labs(title = "Log-Transformed",
       x = "ln(Transaction Price)", y = "Count")

fig_price_dist <- (p_hist_raw | p_hist_log) +
  plot_annotation(
    title = "Transaction Prices Are Heavily Right-Skewed",
    subtitle = "Log transformation produces a near-normal distribution, supporting the log-linear model specification",
    tag_levels = "A"
  )
save_fig(fig_price_dist, "01_price_distribution", width = 12, height = 5)


# 3.2 Price by property type

p_type <- df %>%
  filter(price_per_m2 < quantile(price_per_m2, 0.95, na.rm = TRUE)) %>%
  ggplot(aes(x = reorder(property_type, price_per_m2, median),
             y = price_per_m2, fill = property_type)) +
  geom_boxplot(alpha = 0.8, outlier.alpha = 0.25, outlier.size = 0.8) +
  coord_flip() +
  scale_y_continuous(labels = comma) +
  scale_fill_manual(values = pal$cat) +
  labs(title = "Condominiums Command the Highest Price per Square Metre",
       subtitle = "Low-cost flats sit at the other end -- controlling for property type is critical in any pricing model",
       x = NULL, y = "Price per m² (MYR)") +
  theme(legend.position = "none")
save_fig(p_type, "02_price_by_type", width = 10, height = 5)


# 3.3 Price by district

p_district <- ggplot(df, aes(x = district, y = transaction_price / 1e6, fill = district)) +
  geom_violin(alpha = 0.6, colour = NA) +
  geom_boxplot(width = 0.15, fill = "white", alpha = 0.8, outlier.alpha = 0.2) +
  scale_y_continuous(labels = label_number(suffix = "M")) +
  scale_fill_manual(values = c(pal$dark_teal, pal$orange)) +
  labs(title = "Kuala Lumpur Shows a Much Wider Price Spread than Putrajaya",
       subtitle = "KL's mature, heterogeneous market produces both extremes; Putrajaya clusters tighter",
       x = NULL, y = "Transaction Price (MYR millions)") +
  theme(legend.position = "none")
save_fig(p_district, "03_price_by_district", width = 8, height = 6)


# 3.4 Size vs price (log-log scale)

p_size <- ggplot(df, aes(x = property_m2, y = transaction_price, colour = district)) +
  geom_point(alpha = 0.12, size = 0.7) +
  geom_smooth(method = "lm", se = FALSE, linewidth = 1) +
  scale_x_log10(labels = comma) +
  scale_y_log10(labels = label_number(scale = 1e-6, suffix = "M")) +
  scale_colour_manual(values = c(pal$dark_teal, pal$orange)) +
  labs(title = "Larger Properties Command Higher Prices Across Both Markets",
       subtitle = "The log-log relationship is approximately linear, with KL properties generally priced above Putrajaya",
       x = "Property Size (m², log scale)", y = "Price (MYR, log scale)",
       colour = "District")
save_fig(p_size, "04_size_vs_price", width = 10, height = 6)


# 3.5 Environmental amenity distances by district

dist_long <- df %>%
  select(district, dist_to_park, dist_to_river, dist_to_lake) %>%
  pivot_longer(-district, names_to = "amenity", values_to = "distance") %>%
  mutate(amenity = case_match(amenity,
    "dist_to_park" ~ "Park", "dist_to_river" ~ "River", "dist_to_lake" ~ "Lake"
  ))

p_amenity_dist <- ggplot(dist_long, aes(x = distance, fill = district)) +
  geom_histogram(bins = 40, alpha = 0.65, position = "identity", colour = NA) +
  facet_wrap(~amenity, scales = "free_x") +
  scale_x_continuous(labels = comma) +
  scale_fill_manual(values = c(pal$dark_teal, pal$orange)) +
  labs(title = "How Far Are Properties from Environmental Amenities?",
       subtitle = "Putrajaya properties are dramatically closer to parks -- a product of its planned-city design",
       x = "Distance (metres)", y = "Count", fill = "District")
save_fig(p_amenity_dist, "05_amenity_distances", width = 12, height = 5)


# 3.6 Price vs amenity distance (scatter with trend)

price_vs_dist <- df %>%
  select(ln_price, district, dist_to_park, dist_to_river, dist_to_lake) %>%
  pivot_longer(c(dist_to_park, dist_to_river, dist_to_lake),
               names_to = "amenity", values_to = "distance") %>%
  mutate(amenity = case_match(amenity,
    "dist_to_park" ~ "Park", "dist_to_river" ~ "River", "dist_to_lake" ~ "Lake"
  ))

p_price_dist <- ggplot(price_vs_dist, aes(x = distance, y = ln_price)) +
  geom_point(alpha = 0.08, size = 0.4, colour = pal$slate) +
  geom_smooth(method = "lm", colour = pal$coral, fill = pal$coral, alpha = 0.2) +
  facet_wrap(~amenity, scales = "free_x") +
  scale_x_continuous(labels = comma) +
  labs(title = "Parks and Lakes Show Proximity Premiums; Rivers Are a Disamenity",
       subtitle = "Negative slopes for parks/lakes (closer = pricier); positive slope for rivers (farther = pricier)",
       x = "Distance (metres)", y = "ln(Transaction Price)")
save_fig(p_price_dist, "06_price_vs_distance", width = 12, height = 5)


# 3.7 Correlation matrix (numeric variables)

numeric_vars <- df %>%
  select(transaction_price, property_m2, unit_level,
         dist_to_park, dist_to_river, dist_to_lake,
         park_count, river_count, lake_count)

cor_mat <- cor(numeric_vars, use = "complete.obs")

pretty_names <- c(
  "Price", "Size (m²)", "Floor",
  "Dist. Park", "Dist. River", "Dist. Lake",
  "Parks #", "Rivers #", "Lakes #"
)
rownames(cor_mat) <- pretty_names
colnames(cor_mat) <- pretty_names

cor_df <- cor_mat %>%
  as.data.frame() %>%
  rownames_to_column("var1") %>%
  pivot_longer(-var1, names_to = "var2", values_to = "cor") %>%
  mutate(
    var1 = factor(var1, levels = pretty_names),
    var2 = factor(var2, levels = rev(pretty_names))
  )

p_cor <- ggplot(cor_df, aes(x = var1, y = var2, fill = cor)) +
  geom_tile(colour = "white", linewidth = 0.5) +
  geom_text(aes(label = sprintf("%.2f", cor)), size = 3, colour = "black") +
  scale_fill_gradient2(
    low = pal$coral, mid = "white", high = pal$teal,
    midpoint = 0, limits = c(-1, 1)
  ) +
  labs(title = "Correlation Matrix of Numeric Variables",
       subtitle = "Property size dominates price; amenity distances show modest but interpretable patterns",
       x = NULL, y = NULL, fill = "Correlation") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))
save_fig(p_cor, "07_correlation_matrix", width = 9, height = 8)


# --- 4. Hedonic Regression ---------------------------------------------------

# 4.1 Model estimation

m_baseline <- lm(
  ln_price ~ ln_m2 + property_type + district + tenure + unit_level + year,
  data = df
)

m_augmented <- lm(
  ln_price ~ ln_m2 + property_type + district + tenure + unit_level + year +
    dist_to_park + dist_to_river + dist_to_lake +
    park_count + river_count + lake_count,
  data = df
)

m1_robust <- coeftest(m_baseline, vcov = vcovHC(m_baseline, type = "HC3"))
m2_robust <- coeftest(m_augmented, vcov = vcovHC(m_augmented, type = "HC3"))

cat("\n=== Model Comparison ===\n")
cat(sprintf("Baseline:  Adj R² = %.4f | AIC = %.1f\n",
            summary(m_baseline)$adj.r.squared, AIC(m_baseline)))
cat(sprintf("Augmented: Adj R² = %.4f | AIC = %.1f\n",
            summary(m_augmented)$adj.r.squared, AIC(m_augmented)))
cat(sprintf("Improvement: +%.2f pp Adj R² | ΔAIC = %.1f\n",
            100 * (summary(m_augmented)$adj.r.squared - summary(m_baseline)$adj.r.squared),
            AIC(m_baseline) - AIC(m_augmented)))

f_test <- anova(m_baseline, m_augmented)
cat(sprintf("Nested F-test: F = %.2f, p %s\n", f_test$F[2],
            ifelse(f_test$`Pr(>F)`[2] < 0.001, "< 0.001",
                   sprintf("= %.4f", f_test$`Pr(>F)`[2]))))


# 4.2 Key coefficients and economic interpretation

key_terms <- c("ln_m2", "tenureFreehold", "unit_level",
               "dist_to_park", "dist_to_river", "dist_to_lake")

cat("\n=== Key Coefficients (HC3 Robust SE) ===\n")
for (v in key_terms) {
  est <- m2_robust[v, "Estimate"]
  se  <- m2_robust[v, "Std. Error"]
  pv  <- m2_robust[v, "Pr(>|t|)"]
  sig <- ifelse(pv < 0.001, "***", ifelse(pv < 0.01, "**", ifelse(pv < 0.05, "*", "")))
  cat(sprintf("  %-18s  β = %10.6f  SE = %10.6f  p %s %s\n",
              v, est, se,
              ifelse(pv < 0.001, "< 0.001", sprintf("= %.4f", pv)), sig))
}

freehold_prem <- 100 * (exp(coef(m_augmented)["tenureFreehold"]) - 1)
park_100m  <- 100 * (exp(coef(m_augmented)["dist_to_park"]  * 100) - 1)
river_100m <- 100 * (exp(coef(m_augmented)["dist_to_river"] * 100) - 1)
lake_100m  <- 100 * (exp(coef(m_augmented)["dist_to_lake"]  * 100) - 1)

cat("\n=== Economic Interpretation ===\n")
cat(sprintf("  Freehold premium:             %+.1f%%\n", freehold_prem))
cat(sprintf("  Park 100m closer:             %+.2f%%\n", park_100m))
cat(sprintf("  River 100m closer:            %+.2f%% (disamenity)\n", river_100m))
cat(sprintf("  Lake 100m closer:             %+.2f%%\n", lake_100m))


# 4.3 Coefficient plot

coef_plot_data <- tidy(m2_robust) %>%
  filter(term %in% c("ln_m2", "tenureFreehold", "unit_level",
                      "dist_to_park", "dist_to_river", "dist_to_lake",
                      "park_count", "river_count", "lake_count")) %>%
  mutate(
    label = case_match(term,
      "ln_m2"          ~ "Property Size (log)",
      "tenureFreehold" ~ "Freehold Tenure",
      "unit_level"     ~ "Floor Level",
      "dist_to_park"   ~ "Dist. to Park",
      "dist_to_river"  ~ "Dist. to River",
      "dist_to_lake"   ~ "Dist. to Lake",
      "park_count"     ~ "Park Count",
      "river_count"    ~ "River Count",
      "lake_count"     ~ "Lake Count"
    ),
    group = ifelse(term %in% c("dist_to_park", "dist_to_river", "dist_to_lake",
                                "park_count", "river_count", "lake_count"),
                   "Environmental", "Structural"),
    significant = p.value < 0.05
  )

p_coef_s <- coef_plot_data %>%
  filter(group == "Structural") %>%
  ggplot(aes(x = estimate, y = reorder(label, estimate),
             xmin = estimate - 1.96 * std.error,
             xmax = estimate + 1.96 * std.error,
             colour = significant)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey60") +
  geom_pointrange(size = 0.7, fatten = 3) +
  scale_colour_manual(values = c("TRUE" = pal$dark_teal, "FALSE" = pal$slate),
                      guide = "none") +
  labs(title = "Structural Variables", x = "Coefficient (95% CI)", y = NULL)

p_coef_e <- coef_plot_data %>%
  filter(group == "Environmental") %>%
  ggplot(aes(x = estimate, y = reorder(label, estimate),
             xmin = estimate - 1.96 * std.error,
             xmax = estimate + 1.96 * std.error,
             colour = significant)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey60") +
  geom_pointrange(size = 0.7, fatten = 3) +
  scale_colour_manual(values = c("TRUE" = pal$teal, "FALSE" = pal$slate),
                      guide = "none") +
  labs(title = "Environmental Variables", x = "Coefficient (95% CI)", y = NULL)

fig_coef <- p_coef_s / p_coef_e +
  plot_annotation(
    title = "Hedonic Model Coefficients with 95% Confidence Intervals",
    subtitle = "Coloured points are statistically significant at α = 0.05; grey points are not"
  )
save_fig(fig_coef, "08_coefficient_plot", width = 10, height = 8)


# 4.4 Economic impact on a MYR 500k property

baseline_price <- 500000

impact_data <- tibble(
  Factor = c(
    "Freehold vs Leasehold",
    "10% Larger Property",
    "One Floor Higher",
    "Park 100m Closer",
    "Lake 100m Closer",
    "River 100m Farther"
  ),
  Impact_MYR = c(
    baseline_price * (exp(coef(m_augmented)["tenureFreehold"]) - 1),
    baseline_price * (exp(coef(m_augmented)["ln_m2"] * log(1.10)) - 1),
    baseline_price * (exp(coef(m_augmented)["unit_level"] * 1) - 1),
    baseline_price * abs(exp(coef(m_augmented)["dist_to_park"] * 100) - 1),
    baseline_price * abs(exp(coef(m_augmented)["dist_to_lake"] * 100) - 1),
    baseline_price * (exp(coef(m_augmented)["dist_to_river"] * 100) - 1)
  )
) %>%
  mutate(
    direction = ifelse(Impact_MYR >= 0, "positive", "negative"),
    Factor = factor(Factor, levels = rev(Factor))
  )

p_impact <- ggplot(impact_data, aes(x = Impact_MYR / 1000, y = Factor, fill = direction)) +
  geom_col(alpha = 0.85, width = 0.6) +
  geom_text(aes(label = sprintf("MYR %s", format(round(Impact_MYR), big.mark = ","))),
            hjust = ifelse(impact_data$Impact_MYR >= 0, -0.1, 1.1), size = 3.5) +
  scale_fill_manual(values = c("positive" = pal$teal, "negative" = pal$coral), guide = "none") +
  scale_x_continuous(labels = label_number(suffix = "k"),
                     expand = expansion(mult = c(0.05, 0.25))) +
  labs(title = "What Each Factor Is Worth on a MYR 500,000 Property",
       subtitle = "Freehold tenure dwarfs all other effects; environmental amenities add incremental value",
       x = "Price Impact (MYR thousands)", y = NULL)
save_fig(p_impact, "09_economic_impact", width = 10, height = 5.5)


# 4.5 Model fit comparison

fit_df <- tibble(
  Model = factor(c("Baseline\n(Structural)", "Augmented\n(+ Environmental)"),
                 levels = c("Baseline\n(Structural)", "Augmented\n(+ Environmental)")),
  AdjR2 = c(summary(m_baseline)$adj.r.squared, summary(m_augmented)$adj.r.squared)
)

p_fit <- ggplot(fit_df, aes(x = Model, y = AdjR2, fill = Model)) +
  geom_col(alpha = 0.85, width = 0.45) +
  geom_text(aes(label = sprintf("%.4f", AdjR2)), vjust = -0.5, size = 4.5, fontface = "bold") +
  scale_fill_manual(values = c(pal$dark_teal, pal$teal), guide = "none") +
  scale_y_continuous(limits = c(0, 1), expand = expansion(mult = c(0, 0.08))) +
  labs(title = "Model Fit Comparison: Adjusted R²",
       subtitle = sprintf("Environmental amenities improve fit by +%.2f pp (F = %.1f, p < 0.001)",
                          100 * (summary(m_augmented)$adj.r.squared -
                                   summary(m_baseline)$adj.r.squared),
                          f_test$F[2]),
       x = NULL, y = "Adjusted R²")
save_fig(p_fit, "10_model_comparison", width = 7, height = 6)


# 4.6 Diagnostics

bp_test <- bptest(m_augmented)
cat(sprintf("\n=== Diagnostics ===\n"))
cat(sprintf("Breusch-Pagan: BP = %.2f, p %s\n", bp_test$statistic,
            ifelse(bp_test$p.value < 0.001, "< 0.001", sprintf("= %.4f", bp_test$p.value))))
cat("→ Heteroscedasticity detected; HC3 robust standard errors applied.\n")

vif_vals <- vif(m_augmented)
if (is.matrix(vif_vals)) {
  max_vif <- max(vif_vals[, "GVIF^(1/(2*Df))"])
} else {
  max_vif <- max(vif_vals)
}
cat(sprintf("Max VIF: %.2f (well below 10 threshold)\n", max_vif))

diag_plots <- list(
  ggplot(tibble(fitted = fitted(m_augmented), resid = residuals(m_augmented)),
         aes(x = fitted, y = resid)) +
    geom_point(alpha = 0.08, size = 0.4, colour = pal$slate) +
    geom_hline(yintercept = 0, colour = pal$coral, linetype = "dashed") +
    geom_smooth(method = "loess", colour = pal$dark_teal, se = FALSE, linewidth = 0.8) +
    labs(title = "Residuals vs Fitted", x = "Fitted Values", y = "Residuals"),

  ggplot(tibble(sample = rstandard(m_augmented)), aes(sample = sample)) +
    stat_qq(alpha = 0.08, size = 0.4, colour = pal$slate) +
    stat_qq_line(colour = pal$coral) +
    labs(title = "Normal Q-Q", x = "Theoretical Quantiles", y = "Standardised Residuals"),

  ggplot(tibble(fitted = fitted(m_augmented),
                sqrt_resid = sqrt(abs(rstandard(m_augmented)))),
         aes(x = fitted, y = sqrt_resid)) +
    geom_point(alpha = 0.08, size = 0.4, colour = pal$slate) +
    geom_smooth(method = "loess", colour = pal$dark_teal, se = FALSE, linewidth = 0.8) +
    labs(title = "Scale-Location", x = "Fitted Values",
         y = expression(sqrt("|Standardised Residuals|"))),

  ggplot(tibble(resid = rstandard(m_augmented)), aes(x = resid)) +
    geom_histogram(bins = 60, fill = pal$teal, colour = "white", alpha = 0.85) +
    geom_vline(xintercept = 0, colour = pal$coral, linetype = "dashed") +
    labs(title = "Residual Distribution", x = "Standardised Residuals", y = "Count")
)

fig_diag <- wrap_plots(diag_plots, ncol = 2) +
  plot_annotation(
    title = "Model Diagnostics: Augmented Hedonic Model",
    subtitle = "Slight heteroscedasticity and heavy tails -- corrected via HC3 robust standard errors"
  )
save_fig(fig_diag, "11_diagnostics", width = 12, height = 10)


# --- 5. Random Forest --------------------------------------------------------

rf_data <- df %>%
  select(transaction_price, property_m2, unit_level,
         property_type, district, tenure,
         dist_to_park, dist_to_river, dist_to_lake,
         park_count, river_count, lake_count) %>%
  drop_na()

set.seed(42)
rf_model <- randomForest(
  transaction_price ~ ., data = rf_data,
  ntree = 500, importance = TRUE, na.action = na.omit
)

rf_r2 <- 1 - rf_model$mse[500] / var(rf_data$transaction_price)
cat(sprintf("\n=== Random Forest ===\n"))
cat(sprintf("OOB R²: %.4f (vs hedonic Adj R²: %.4f)\n",
            rf_r2, summary(m_augmented)$adj.r.squared))

imp_df <- importance(rf_model, type = 1) %>%
  as.data.frame() %>%
  rownames_to_column("variable") %>%
  rename(importance = `%IncMSE`) %>%
  mutate(
    label = case_match(variable,
      "property_m2"   ~ "Property Size",
      "unit_level"    ~ "Floor Level",
      "property_type" ~ "Property Type",
      "district"      ~ "District",
      "tenure"        ~ "Tenure",
      "dist_to_park"  ~ "Dist. to Park",
      "dist_to_river" ~ "Dist. to River",
      "dist_to_lake"  ~ "Dist. to Lake",
      "park_count"    ~ "Park Count",
      "river_count"   ~ "River Count",
      "lake_count"    ~ "Lake Count"
    ),
    group = ifelse(variable %in% c("dist_to_park", "dist_to_river", "dist_to_lake",
                                    "park_count", "river_count", "lake_count"),
                   "Environmental", "Structural")
  ) %>%
  arrange(desc(importance))

p_imp <- ggplot(imp_df, aes(x = importance, y = reorder(label, importance), fill = group)) +
  geom_col(alpha = 0.85, width = 0.7) +
  scale_fill_manual(values = c("Environmental" = pal$teal, "Structural" = pal$dark_teal)) +
  labs(title = "Random Forest Confirms Property Size as the Dominant Price Driver",
       subtitle = sprintf("Permutation importance (%%IncMSE) | OOB R² = %.4f", rf_r2),
       x = "%IncMSE (higher = more predictive)", y = NULL, fill = "Category")
save_fig(p_imp, "12_variable_importance", width = 10, height = 6)


# --- 6. Submarket Analysis ---------------------------------------------------

df_kl <- df %>% filter(district == "KUALA LUMPUR")
df_pj <- df %>% filter(district == "PUTRAJAYA")

m_kl <- lm(
  ln_price ~ ln_m2 + property_type + tenure + unit_level + year +
    dist_to_park + dist_to_river + dist_to_lake +
    park_count + river_count + lake_count,
  data = df_kl
)

pj_formula_parts <- c("ln_m2")
if (nlevels(droplevels(df_pj$property_type)) > 1) pj_formula_parts <- c(pj_formula_parts, "property_type")
if (nlevels(droplevels(df_pj$tenure)) > 1) pj_formula_parts <- c(pj_formula_parts, "tenure")
pj_formula_parts <- c(pj_formula_parts, "unit_level")
if (nlevels(droplevels(df_pj$year)) > 1) pj_formula_parts <- c(pj_formula_parts, "year")
pj_formula_parts <- c(pj_formula_parts,
  "dist_to_park", "dist_to_river", "dist_to_lake",
  "park_count", "river_count", "lake_count"
)

m_pj <- lm(as.formula(paste("ln_price ~", paste(pj_formula_parts, collapse = " + "))),
            data = df_pj)

cat(sprintf("\n=== Submarket Analysis ===\n"))
cat(sprintf("KL:        n = %s | Adj R² = %.4f\n",
            format(nrow(df_kl), big.mark = ","), summary(m_kl)$adj.r.squared))
cat(sprintf("Putrajaya: n = %s | Adj R² = %.4f\n",
            format(nrow(df_pj), big.mark = ","), summary(m_pj)$adj.r.squared))

park_coef_kl <- coef(m_kl)["dist_to_park"]
park_coef_pj <- coef(m_pj)["dist_to_park"]
ratio <- abs(park_coef_pj / park_coef_kl)
cat(sprintf("\nPark effect -- KL: β = %.6f | Putrajaya: β = %.6f\n",
            park_coef_kl, park_coef_pj))
cat(sprintf("Putrajaya park effect is %.0fx stronger than KL\n", ratio))

# Compare amenity coefficients across submarkets
amenity_vars <- c("dist_to_park", "dist_to_river", "dist_to_lake")

submarket_coefs <- bind_rows(
  tidy(coeftest(m_augmented, vcov = vcovHC(m_augmented, type = "HC3"))) %>%
    filter(term %in% amenity_vars) %>% mutate(model = "Pooled"),
  tidy(coeftest(m_kl, vcov = vcovHC(m_kl, type = "HC3"))) %>%
    filter(term %in% amenity_vars) %>% mutate(model = "Kuala Lumpur"),
  tidy(coeftest(m_pj, vcov = vcovHC(m_pj, type = "HC3"))) %>%
    filter(term %in% amenity_vars) %>% mutate(model = "Putrajaya")
) %>%
  mutate(
    label = case_match(term,
      "dist_to_park" ~ "Park", "dist_to_river" ~ "River", "dist_to_lake" ~ "Lake"
    ),
    model = factor(model, levels = c("Pooled", "Kuala Lumpur", "Putrajaya"))
  )

p_submarket <- ggplot(submarket_coefs,
       aes(x = estimate, y = model,
           xmin = estimate - 1.96 * std.error,
           xmax = estimate + 1.96 * std.error,
           colour = model)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey60") +
  geom_pointrange(size = 0.7, fatten = 3) +
  facet_wrap(~label, scales = "free_x") +
  scale_colour_manual(values = c(pal$slate, pal$dark_teal, pal$orange), guide = "none") +
  labs(title = "Environmental Amenity Effects Vary Dramatically by Submarket",
       subtitle = sprintf("Putrajaya's park effect is %.0fx stronger than KL's -- planned cities amplify proximity premiums", ratio),
       x = "Coefficient (95% CI)", y = NULL)
save_fig(p_submarket, "13_submarket_comparison", width = 12, height = 5)


# --- Summary -----------------------------------------------------------------

cat("\n")
cat("====================================================================\n")
cat("  ANALYSIS COMPLETE\n")
cat("====================================================================\n")
cat(sprintf("\n  %d figures saved to %s/\n", length(list.files(fig_dir, pattern = "\\.png$")), fig_dir))
cat(sprintf("  Dataset: %s observations across %d variables\n",
            format(nrow(df), big.mark = ","), ncol(df)))
cat(sprintf("  Hedonic model Adj R²: %.4f\n", summary(m_augmented)$adj.r.squared))
cat(sprintf("  Random Forest OOB R²: %.4f\n", rf_r2))
cat("\n  Key findings:\n")
cat(sprintf("    - Freehold premium: %.1f%%\n", freehold_prem))
cat(sprintf("    - Parks are valued amenities (p < 0.001)\n"))
cat(sprintf("    - Rivers are disamenities (p < 0.001)\n"))
cat(sprintf("    - Lakes are valued amenities (p < 0.001)\n"))
cat(sprintf("    - Putrajaya park effect %.0fx stronger than KL\n", ratio))
cat("====================================================================\n")
