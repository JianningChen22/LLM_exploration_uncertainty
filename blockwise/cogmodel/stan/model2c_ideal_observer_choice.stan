// Model 2c: Q-learning + directed-exploration bonus by ideal Bayesian observer's epistemic uncertainty.

functions {
  vector ep_loglik_m2c(int T, array[] int choices, array[] int rewards,
                       array[] real epistemic0, array[] real epistemic1,
                       real alpha, real beta_, real phi) {
    vector[T] ll;
    vector[2] Q = rep_vector(0.5, 2);
    for (t in 1 : T) {
      real logit_p = beta_ * (Q[2] - Q[1]) + phi * (epistemic1[t] - epistemic0[t]);
      ll[t] = bernoulli_logit_lpmf(choices[t] | logit_p);

      int c = choices[t];
      real r = rewards[t];
      Q[c + 1] += alpha * (r - Q[c + 1]);
    }
    return ll;
  }
}

data {
  int<lower=1> n_episodes;
  int<lower=1> T;
  array[n_episodes, T] int<lower=0, upper=1> choices;
  array[n_episodes, T] int<lower=0, upper=1> rewards;
  array[n_episodes, T] real epistemic0; // ideal-observer epistemic uncertainty, arm 0
  array[n_episodes, T] real epistemic1; // ideal-observer epistemic uncertainty, arm 1

  int<lower=0> n_episodes_heldout;
  array[n_episodes_heldout, T] int<lower=0, upper=1> choices_heldout;
  array[n_episodes_heldout, T] int<lower=0, upper=1> rewards_heldout;
  array[n_episodes_heldout, T] real epistemic0_heldout;
  array[n_episodes_heldout, T] real epistemic1_heldout;
}

parameters {
  real<lower=0, upper=1> alpha;
  real<lower=0> beta_;
  real phi;
}

transformed parameters {
  array[n_episodes, T] real log_lik;
  for (e in 1 : n_episodes) {
    log_lik[e] = to_array_1d(ep_loglik_m2c(T, choices[e], rewards[e], epistemic0[e], epistemic1[e],
                                           alpha, beta_, phi));
  }
}

model {
  alpha ~ beta(2, 2);
  beta_ ~ lognormal(0, 1);
  phi ~ normal(0, 2);
  for (e in 1 : n_episodes) {
    target += sum(log_lik[e]);
  }
}

generated quantities {
  real heldout_loglik = 0;
  for (e in 1 : n_episodes_heldout) {
    heldout_loglik += sum(ep_loglik_m2c(T, choices_heldout[e], rewards_heldout[e],
                                        epistemic0_heldout[e], epistemic1_heldout[e],
                                        alpha, beta_, phi));
  }
}
