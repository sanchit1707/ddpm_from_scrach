import torch

class NoiseScheduler:
    def __init__(self,num_timestamps,beta_start,beta_end):

        self.num_timesteps=num_timestamps
        self.beta_start=beta_start
        self.beta_end=beta_end

        self.betas=torch.linspace(beta_start,beta_end,num_timestamps)
        self.alphas=1-self.betas
        self.alpha_cum_prod=torch.cumprod(self.alphas,dim=0)
        self.sqrt_alphas_cum_prod=torch.sqrt(self.alpha_cum_prod)
        self.sqrt_minus_alphas_cum_prod=torch.sqrt(1-self.alpha_cum_prod)


    def noise_forward(self,original,noise,t):
        original_shape=original.shape
        batch_size=original_shape[0]

        sqrt_alphas_cum_prod=self.sqrt_alphas_cum_prod[t].reshape(batch_size)
        sqrt_minus_alphas_cum_prod=self.sqrt_minus_alphas_cum_prod[t].reshape(batch_size)

        for _ in range(len(original_shape)-1):
            sqrt_alphas_cum_prod=sqrt_alphas_cum_prod.unsqueeze(-1)
            sqrt_minus_alphas_cum_prod=sqrt_minus_alphas_cum_prod.unsqueeze(-1)

        return sqrt_minus_alphas_cum_prod*original + sqrt_minus_alphas_cum_prod*noise
    
    def prev_sampling(self,xt,noise_pred,t):

        X0=(xt-(self.sqrt_minus_alphas_cum_prod[t]*noise_pred))/self.sqrt_alphas_cum_prod[t]
        mean=(xt-((self.betas[t])*noise_pred/self.self.sqrt_minus_alphas_cum_prod))/self.alphas[t]

        if(t==0):
            return mean , X0
        else:
            variance=(self.betas[t])*(1-self.alpha_cum_prod[t-1])/(1-self.alpha_cum_prod[t])
            sigma=variance**0.5
            z=torch.randn(xt.shape).to(xt.device)
            return mean+sigma*z,X0