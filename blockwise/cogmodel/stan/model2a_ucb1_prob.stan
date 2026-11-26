// Model 2a: Q-learning + UCB1-style directed-exploration bonus

functions {
  vector ep_loglik_m2a(int T, array[] int choices, array[] int rewards, array[] real p_arm0,
                       real alpha, real beta_, real phi, real eps, real sigma) {
    vector[T] ll;
    vector[2] Q = rep_vector(0.5, 2);
    vector[2] N = rep_vector(0.0, 2);
    for (t in 1 : T) {
      real n_total = N[1] + N[2];
      vector[2] U;
      U[1] = sqrt(2 * log(n_total + 1) / (N[1] + eps));
      U[2] = sqrt(2 * log(n_total + 1) / (N[2] + eps));
      real mu = inv_logit(beta_ * (Q[2] - Q[1]) + phi * (U[2] - U[1]));
      ll[t] = normal_lpdf(p_arm0[t] | mu, sigma);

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
  array[n_episodes, T] real<lower=0, upper=1> p_arm0;

  int<lower=0> n_episodes_heldout;
  array[n_episodes_heldout, T] int<lower=0, upper=1> choices_heldout;
  array[n_episodes_heldout, T] int<lower=0, upper=1> rewards_heldout;
  array[n_episodes_heldout, T] real<lower=0, upper=1> p_arm0_heldout;
}

transformed data {
  real eps = 0.1;
}

parameters {
  real<lower=0, upper=1> alpha;
  real<lower=0> beta_;
  real phi;
  real<lower=0> sigma;
}

transformed parameters {
  array[n_episodes, T] real log_lik;
  for (e in 1 : n_episodes) {
    log_lik[e] = to_array_1d(ep_loglik_m2a(T, choices[e], rewards[e], p_arm0[e], alpha, beta_, phi, eps, sigma));
  }
}

model {
  alpha ~ beta(2, 2);
  beta_ ~ lognormal(0, 1);
  phi ~ normal(0, 2);
  sigma ~ exponential(2);
  for (e in 1 : n_episodes) {
    target += sum(log_lik[e]);
  }
}

generated quantities {
  real heldout_loglik = 0;
  for (e in 1 : n_episodes_heldout) {
    heldout_loglik += sum(ep_loglik_m2a(T, choices_heldout[e], rewards_heldout[e], p_arm0_heldout[e],
                                        alpha, beta_, phi, eps, sigma));
  }
}
