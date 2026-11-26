// Model 2a: Q-learning + UCB1-style directed-exploration bonus

functions {
  vector ep_loglik_m2a(int T, array[] int choices, array[] int rewards,
                       real alpha, real beta_, real phi, real eps) {
    vector[T] ll;
    vector[2] Q = rep_vector(0.5, 2);
    vector[2] N = rep_vector(0.0, 2);
    for (t in 1 : T) {
      real n_total = N[1] + N[2];
      vector[2] U;
      U[1] = sqrt(2 * log(n_total + 1) / (N[1] + eps));
      U[2] = sqrt(2 * log(n_total + 1) / (N[2] + eps));
      real logit_p = beta_ * (Q[2] - Q[1]) + phi * (U[2] - U[1]);
      ll[t] = bernoulli_logit_lpmf(choices[t] | logit_p);

      int c = choices[t];
      real r = rewards[t];
      Q[c + 1] += alpha * (r - Q[c + 1]);
      N[1] *= (1 - alpha);
      N[2] *= (1 - alpha);
      N[c + 1] += 1;
    }
    return ll;
  }
}

data {
  int<lower=1> n_episodes;
  int<lower=1> T;
  array[n_episodes, T] int<lower=0, upper=1> choices;
  array[n_episodes, T] int<lower=0, upper=1> rewards;

  // Held-out episodes for K-fold CV scoring (generated quantities below). Pass
  // n_episodes_heldout=0 with empty arrays for a full-data fit that needs no CV scoring.
  int<lower=0> n_episodes_heldout;
  array[n_episodes_heldout, T] int<lower=0, upper=1> choices_heldout;
  array[n_episodes_heldout, T] int<lower=0, upper=1> rewards_heldout;
}

transformed data {
  real eps = 0.1;
}

parameters {
  real<lower=0, upper=1> alpha;
  real<lower=0> beta_;
  real phi;
}

transformed parameters {
  array[n_episodes, T] real log_lik;
  for (e in 1 : n_episodes) {
    log_lik[e] = to_array_1d(ep_loglik_m2a(T, choices[e], rewards[e], alpha, beta_, phi, eps));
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
    heldout_loglik += sum(ep_loglik_m2a(T, choices_heldout[e], rewards_heldout[e], alpha, beta_, phi, eps));
  }
}
