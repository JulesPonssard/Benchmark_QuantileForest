library(mlr3)
library(data.table)
library(mlr3tuning)
library(mlr3learners)


airfoil.dt <- fread(
  "./tp9/data/airfoil_self_noise.dat",
  header = FALSE
)
setnames(airfoil.dt, c(
  "frequency",
  "attack_angle",
  "chord_length",
  "free_stream_velocity",
  "suction_side_displacement_thickness",
  "scaled_sound_pressure"
))


concrete.dt <- as.data.table(
  readxl::read_excel("./tp9/data/Concrete_Data.xls")
)

setnames(concrete.dt, c(
  "cement", "Blast_Furnace_Slag", "fly_ash", "water",
  "superplasticizer", "coarse_aggregate",
  "fine_aggregate", "age", "strength"
))



enb.dt <- as.data.table(
  readxl::read_excel("./tp9/data/ENB2012_data.xlsx")
)

enb.dt <- enb.dt[, c(paste0("X", 1:8), "Y1"), with = FALSE]



airfoil.task <- mlr3::TaskRegr$new(
  id = "airfoil",
  backend = airfoil.dt,
  target = "scaled_sound_pressure"
)

concrete.task <- mlr3::TaskRegr$new(
  id = "concrete",
  backend = concrete.dt,
  target = "strength"
)

enb.task <- mlr3::TaskRegr$new(
  id = "enb",
  backend = enb.dt,
  target = "Y1"
)










kknn_tuned <- mlr3tuning::auto_tuner(
  tuner = mlr3tuning::tnr("grid_search", resolution = 30),
  id = "kknn_tuned",
  
  learner = mlr3learners::LearnerRegrKKNN$new()$configure(
    id = "kknn_tuned",
    k = paradox::to_tune(1, 30)
  ),
  
  resampling = mlr3::rsmp("cv", folds = 5),
  measure = mlr3::msr("regr.mse"),
  term_evals = 30
)


source("./LearnerRegrQuantregForest/R/Learner.R")

# Grilles espacees : plages larges sans multiplier les ajustements.
grille_ntree <- c(10L, 25L, 50L, 75L, 100L, 150L, 250L, 400L,
                 600L, 800L, 1000L, 1500L)
grille_nodesize <- c(1L, 3L, 4L, 5L, 15L, 20L,
                    30L, 40L, 60L)

regr_tuned_ntree <- mlr3tuning::auto_tuner(
  tuner = mlr3tuning::tnr("grid_search"),
  id = "regr_tuned_ntree",

  learner = LearnerRegrQuantregForest$new()$configure(
    ntree = paradox::to_tune(grille_ntree),
    nodesize = 5L
  ),

  resampling = mlr3::rsmp("cv", folds = 5),
  measure = mlr3::msr("regr.mse"),
  term_evals = length(grille_ntree)
)

regr_tuned_nsize <- mlr3tuning::auto_tuner(
  tuner = mlr3tuning::tnr("grid_search"),
  id = "regr_tuned_nsize",

  learner = LearnerRegrQuantregForest$new()$configure(
    ntree = 500L,
    nodesize = paradox::to_tune(grille_nodesize)
  ),

  resampling = mlr3::rsmp("cv", folds = 5),
  measure = mlr3::msr("regr.mse"),
  term_evals = length(grille_nodesize)
)

# Executer cette definition avant de construire ma_grille.
# Toutes les valeurs valides : 1:5 pour Airfoil, 1:8 pour Concrete/ENB.
grille_nodesize_mtry <- c(1L, 3L, 5L, 10L, 50L, 100L, 200L, 500L, 1000L)

creer_tuner_mtry <- function(task) {
  p <- min(8L, length(task$feature_names))
  foret_mtry <- LearnerRegrQuantregForest$new()$configure(
    mtry = paradox::to_tune(1L, as.integer(p)),
    ntree = 500L,
    nodesize = paradox::to_tune(grille_nodesize_mtry)
  )
  foret_mtry$predict_sets <- c("train", "test")

  mlr3tuning::auto_tuner(
    tuner = mlr3tuning::tnr("grid_search", resolution = p),
    id = "regr_tuned_mtry_nodesize",
    learner = foret_mtry,
    resampling = mlr3::rsmp("cv", folds = 5),
    measure = mlr3::msr("regr.mse"),
    term_evals = p * length(grille_nodesize_mtry)
  )
}


foret <- regr_tuned_nsize$learner
foret$predict_sets <- c("train", "test")

foret_ntree <- regr_tuned_ntree$learner
foret_ntree$predict_sets <- c("train", "test")

learner_liste = list(
        mlr3::LearnerRegrFeatureless$new()$configure(id="featureless"),
        mlr3learners::LearnerRegrCVGlmnet$new()$configure(id="cv_glmnet"),
        kknn_tuned,
        regr_tuned_ntree,
        regr_tuned_nsize,
        LearnerRegrQuantregForest$new()$configure(id="quantregforest")
        )


kfoldcv <- mlr3::rsmp("cv", folds = 5)

task_liste <- list(airfoil.task, concrete.task, enb.task)
set.seed(42)
# Un tuner mtry par tache, avec les memes plis externes que les autres
# algorithmes de cette tache. Reexecuter ce bloc apres tout changement de grille.
ma_grille <- data.table::rbindlist(lapply(task_liste, function(task) {
  mlr3::benchmark_grid(
    tasks = list(task),
    learners = c(learner_liste, list(creer_tuner_mtry(task))),
    resamplings = kfoldcv$clone(deep = TRUE)
  )
}))

system.time(({
    future::plan("multisession")
    bench_result <- mlr3::benchmark(ma_grille, store_models = TRUE)

}))


#best param nsize
meilleurs <- mlr3tuning::extract_inner_tuning_results(bench_result)

meilleurs[learner_id == "regr_tuned_nsize",
  .(task_id, iteration, nodesize, regr.mse)
]


#best param ntree
meilleurs_ntree <- mlr3tuning::extract_inner_tuning_results(bench_result)

meilleurs_ntree[learner_id == "regr_tuned_ntree",
  .(task_id, iteration, ntree, regr.mse)
]


score_dt <- bench_result$score(mlr3::msr("regr.mse"))



library(ggplot2)

ggplot(
  score_dt,
  aes(x = regr.mse, y = learner_id)
) +
  geom_point(
    shape = 1,
    position = position_jitter(width = 0, height = 0.1)
  ) +
  facet_wrap(~ task_id, scales = "free_x", ncol = 1) +
  labs(
    x = "Mean squared error (lower is better)",
    y = "Learner"
  ) +
  theme_minimal()


library(data.table)
library(ggplot2)





archives <- mlr3tuning::extract_inner_tuning_archives(bench_result)
archives <- archives[learner_id == "regr_tuned_nsize"]
archives[, nodesize := as.integer(as.character(nodesize))]

mesure_train <- mlr3::msr("regr.mse")
mesure_train$predict_sets <- "train"

archives[, mse_train := vapply(
  resample_result,
  function(rr) unname(rr$aggregate(mesure_train)),
  numeric(1)
)]

courbes <- archives[, .(
  Entrainement = mean(mse_train),
  Validation = mean(regr.mse)
), by = .(task_id, nodesize)]

courbes <- melt(
  courbes,
  id.vars = c("task_id", "nodesize"),
  variable.name = "Courbe",
  value.name = "MSE"
)

ggplot(courbes, aes(nodesize, MSE, color = Courbe)) +
  geom_vline(
    data = courbes[Courbe == "Validation", .SD[which.min(MSE)], by = task_id],
    aes(xintercept = nodesize), color = "black", linewidth = 0.6
  ) +
  geom_line(linewidth = 1) +
  geom_point() +
  facet_wrap(~ task_id, scales = "free_y") +
  labs(x = "Taille des nœuds", y = "MSE moyenne", color = NULL,
       caption = "Trait noir : minimum de la MSE moyenne de validation.") +
  theme_minimal()


  courbes[Courbe == "Validation",
  .SD[which.min(MSE)],
  by = task_id
]





archives <- mlr3tuning::extract_inner_tuning_archives(bench_result)
archives <- archives[learner_id == "regr_tuned_ntree"]
archives[, ntree := as.integer(as.character(ntree))]

mesure_train <- mlr3::msr("regr.mse")
mesure_train$predict_sets <- "train"

archives[, mse_train := vapply(
  resample_result,
  function(rr) unname(rr$aggregate(mesure_train)),
  numeric(1)
)]

courbes <- archives[, .(
  Entrainement = mean(mse_train),
  Validation = mean(regr.mse)
), by = .(task_id, ntree)]

courbes <- melt(
  courbes,
  id.vars = c("task_id", "ntree"),
  variable.name = "Courbe",
  value.name = "MSE"
)

ggplot(courbes, aes(ntree, MSE, color = Courbe)) +
  geom_vline(
    data = courbes[Courbe == "Validation", .SD[which.min(MSE)], by = task_id],
    aes(xintercept = ntree), color = "black", linewidth = 0.6
  ) +
  geom_line(linewidth = 1) +
  geom_point() +
  facet_wrap(~ task_id, scales = "free_y") +
  labs(x = "Nombre d'arbres", y = "MSE moyenne", color = NULL,
       caption = "Trait noir : minimum de la MSE moyenne de validation.") +
  theme_minimal()


  courbes[Courbe == "Validation",
  .SD[which.min(MSE)],
  by = task_id
]



# Le graphique nodesize simple est deja trace plus haut : moyenne par dataset
# et par nodesize, sur les scores des validations internes des plis externes.
# Voici les parametres effectivement choisis separement pour chaque pli externe.
choix_nodesize <- mlr3tuning::extract_inner_tuning_results(bench_result)
choix_nodesize <- choix_nodesize[learner_id == "regr_tuned_nsize",
  .(task_id, iteration, nodesize, regr.mse)
]
print(choix_nodesize[order(task_id, iteration)])

# Courbes mtry pour chaque nodesize : executer ligne par ligne apres le benchmark.
# Ne pas moyenner les differents nodesize : chaque panneau garde sa valeur fixe.
archives <- mlr3tuning::extract_inner_tuning_archives(bench_result)
archives <- archives[learner_id == "regr_tuned_mtry_nodesize"]
if (nrow(archives) == 0L) {
  stop("Reexecuter creer_tuner_mtry, ma_grille puis le benchmark avec la grille combinee.")
}
archives[, mtry := as.integer(as.character(mtry))]
archives[, nodesize := as.integer(as.character(nodesize))]

mesure_train <- mlr3::msr("regr.mse")
mesure_train$predict_sets <- "train"

archives[, mse_train := vapply(
  resample_result,
  function(rr) unname(rr$aggregate(mesure_train)),
  numeric(1)
)]

courbes <- archives[, .(
  Entrainement = mean(mse_train),
  Validation = mean(regr.mse)
), by = .(task_id, mtry, nodesize)]

courbes <- melt(
  courbes,
  id.vars = c("task_id", "mtry", "nodesize"),
  variable.name = "Courbe",
  value.name = "MSE"
)



nodesize_gardes <- tail(sort(unique(courbes$nodesize)), 5)

courbes <- courbes[nodesize %in% c(500,1000)]

ggplot(courbes, aes(mtry, MSE, color = Courbe)) +
  geom_vline(
    data = courbes[Courbe == "Validation", .SD[which.min(MSE)],
                   by = .(task_id, nodesize)],
    aes(xintercept = mtry), color = "black", linewidth = 0.6
  ) +
  geom_line(linewidth = 1) +
  geom_point() +
  facet_grid(task_id ~ nodesize, scales = "free_y", labeller = label_both) +
  scale_x_continuous(breaks = 1:8) +
  labs(x = "Nombre de variables candidates (mtry)", y = "MSE moyenne", color = NULL,
       caption = "Trait noir : meilleur mtry sur la validation moyenne, pour ce nodesize.") +
  theme_minimal()

# Minimum de la courbe moyenne pour chaque dataset et chaque nodesize.
courbes[Courbe == "Validation",
  .SD[which.min(MSE)],
  by = .(task_id, nodesize)
]

# Couples effectivement choisis par AutoTuner, separement dans chaque pli externe.
meilleurs_mtry <- mlr3tuning::extract_inner_tuning_results(bench_result)
meilleurs_mtry[learner_id == "regr_tuned_mtry_nodesize",
  .(task_id, iteration, mtry, nodesize, regr.mse)
]
