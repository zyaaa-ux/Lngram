## 	Lngram: N-gram Conditional Memory in Latent Space 

Lngram upgrades Engram from modeling on **tokenizer IDs** to modeling on **hidden-state IDs**.  
With this design, Lngram achieves stronger performance while naturally supporting deployment on models beyond the language domain, including models in other modalities.

The paper is available at https://arxiv.org/abs/2605.24869.

It is recommended to start the reproduction with a single-table lngram combined with approximate gradient backpropagation, which can already achieve performance superior to the baseline model. Training the multi-table version is more complex and prone to convergence issues; moreover, exact gradient computation is relatively slow.


