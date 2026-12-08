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

regr_tuned_ntree <- mlr3tuning::auto_tuner(
  tuner = mlr3tuning::tnr("grid_search", resolution = 30),
  id = "regr_tuned_ntree",

  learner = LearnerRegrQuantregForest$new()$configure(
    ntree = paradox::to_tune(100, 1000)
  ),

  resampling = mlr3::rsmp("cv", folds = 5),
  measure = mlr3::msr("regr.mse"),
  term_evals = 30
)

regr_tuned_nsize <- mlr3tuning::auto_tuner(
  tuner = mlr3tuning::tnr("grid_search", resolution = 30),
  id = "regr_tuned_nsize",

  learner = LearnerRegrQuantregForest$new()$configure(
    ntree = 500L,
    nodesize = paradox::to_tune(1, 30)
  ),

  resampling = mlr3::rsmp("cv", folds = 5),
  measure = mlr3::msr("regr.mse"),
  term_evals = 30
)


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


kfoldcv <- mlr3::rsmp("cv")
kfoldcv <- mlr3::ResamplingCV$new() 
kfoldcv$param_set$values$folds <- 5

task_liste <- list(airfoil.task, concrete.task, enb.task)
set.seed(42)
ma_grille <- mlr3::benchmark_grid(
 task_liste, learner_liste, kfoldcv) 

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
  geom_line(linewidth = 1) +
  geom_point() +
  facet_wrap(~ task_id, scales = "free_y") +
  labs(x = "Taille des nœuds", y = "MSE moyenne", color = NULL) +
  theme_minimal()


  courbes[Courbe == "Validation",
  .SD[which.min(MSE)],
  by = task_id
]





archives <- mlr3tuning::extract_inner_tuning_archives(bench_result)
archives <- archives[learner_id == "regr_tuned_ntree"]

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
  geom_line(linewidth = 1) +
  geom_point() +
  facet_wrap(~ task_id, scales = "free_y") +
  labs(x = "Nombre d'arbres", y = "MSE moyenne", color = NULL) +
  theme_minimal()


  courbes[Courbe == "Validation",
  .SD[which.min(MSE)],
  by = task_id
]



archives_nodesize <- mlr3tuning::extract_inner_tuning_archives(bench_result)
archives_nodesize <- archives_nodesize[learner_id == "regr_tuned_nsize"]
choix_nodesize <- mlr3tuning::extract_inner_tuning_results(bench_result)
choix_nodesize <- choix_nodesize[
  learner_id == "regr_tuned_nsize",
  .(task_id, iteration, nodesize)
]

if (nrow(archives_nodesize) == 0L || nrow(choix_nodesize) == 0L) {
  stop("Aucun resultat pour regr_tuned_nsize dans bench_result.")
}

mesure_subtrain <- mlr3::msr("regr.mse")
mesure_subtrain$predict_sets <- "train"
archives_nodesize[, mse_subtrain := vapply(
  resample_result,
  function(rr) unname(rr$aggregate(mesure_subtrain)),
  numeric(1)
)]

courbes_nodesize_plis <- data.table::melt(
  archives_nodesize[, .(task_id, iteration, nodesize,
    Subtrain = mse_subtrain, Validation = regr.mse)],
  id.vars = c("task_id", "iteration", "nodesize"),
  variable.name = "Ensemble",
  value.name = "MSE"
)

graph_nodesize_plis <- ggplot(
  courbes_nodesize_plis,
  aes(x = nodesize, y = MSE, color = Ensemble)
) +
  geom_vline(
    data = choix_nodesize,
    aes(xintercept = nodesize, linetype = "Choisi par AutoTuner"),
    color = "black", linewidth = 0.6
  ) +
  geom_vline(
    aes(xintercept = 5, linetype = "Defaut : 5"),
    color = "grey40", linewidth = 0.6
  ) +
  geom_line(linewidth = 0.7) +
  geom_point(size = 1.5) +
  facet_grid(
    task_id ~ iteration,
    scales = "free_y",
    labeller = labeller(iteration = function(x) paste("Pli", x))
  ) +
  scale_color_manual(values = c(Subtrain = "#F8766D", Validation = "#00BFC4")) +
  scale_linetype_manual(values = c("Choisi par AutoTuner" = "solid", "Defaut : 5" = "dashed")) +
  labs(
    title = "Effet de nodesize par pli externe",
    x = "nodesize (taille minimale des feuilles)",
    y = "MSE moyenne sur les plis internes",
    color = NULL, linetype = NULL,
    caption = "Si la valeur choisie est 5, les deux lignes verticales se superposent."
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")

print(graph_nodesize_plis)

graph_nodesize_zoom <- graph_nodesize_plis +
  coord_cartesian(xlim = c(1, 10)) +
  scale_x_continuous(breaks = 1:10) +
  labs(title = "Effet de nodesize par pli externe : zoom de 1 a 10")

print(graph_nodesize_zoom)

print(choix_nodesize[order(task_id, iteration)])
