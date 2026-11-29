# Mixed-effects logistic regression of reader correctness (secondary analysis); called by score_secondary.py.
#   Rscript glmm.R <data.csv> <out.json>
# correct ~ plot + failure [+ condition] + (1 | run) + (1 | reader), and a likelihood-ratio test of the plot x failure
# interaction (main model only; the full plot x failure x condition model is not identifiable: some failures are
# never answered correctly).
suppressPackageStartupMessages({library(lme4); library(jsonlite)})
a <- commandArgs(TRUE)
d <- read.csv(a[1], stringsAsFactors = TRUE)
d$plot <- relevel(d$plot, "lc_loss")
d$failure <- relevel(d$failure, "healthy")
has_cond <- "condition" %in% names(d)
if (has_cond) d$condition <- relevel(d$condition, "plain")
ctl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
f <- correct ~ plot + failure + (1 | run) + (1 | reader)
if (has_cond) f <- update(f, . ~ . + condition)
m <- glmer(f, data = d, family = binomial, control = ctl)
fe <- summary(m)$coefficients
vc <- as.data.frame(VarCorr(m))
out <- list(n = nrow(d), runs = nlevels(factor(d$run)), readers = nlevels(factor(d$reader)),
            fixed = setNames(lapply(seq_len(nrow(fe)), function(i) unname(fe[i, 1:2])), rownames(fe)),
            random_sd = setNames(as.list(vc$sdcor), vc$grp), converged = is.null(m@optinfo$conv$lme4$messages),
            warnings = m@optinfo$conv$lme4$messages)
if (!has_cond) {
  m2 <- update(m, . ~ . + plot:failure)
  t <- anova(m, m2)
  out$interaction <- list(chisq = t$Chisq[2], df = t$Df[2], p = t$`Pr(>Chisq)`[2])
}
write_json(out, a[2], auto_unbox = TRUE, digits = NA, null = "null")
