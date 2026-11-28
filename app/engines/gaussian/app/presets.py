"""Presets fill only absent fields. Explicit values, including zero/false, are preserved."""
PRESETS={
 'custom':{'max_frames':24,'target_resolution':640,'gaussian_count':50000,'training_iterations':1000,'completion_steps':30},
 'draft':{'max_frames':12,'target_resolution':512,'gaussian_count':18000,'training_iterations':150,'completion_steps':15},
 'balanced':{'max_frames':24,'target_resolution':768,'gaussian_count':100000,'training_iterations':1500,'completion_steps':30},
 'high':{'max_frames':48,'target_resolution':1024,'gaussian_count':250000,'training_iterations':5000,'completion_steps':50}}
def resolve(parameters):
    return {**PRESETS[parameters.get('quality_preset','custom')],**parameters}
