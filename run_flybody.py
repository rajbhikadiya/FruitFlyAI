from flybody.fly_envs import template_task

print("Creating FlyBody environment...")

env = template_task()

print("FlyBody environment created successfully!")

print("\nACTION SPEC:")
print(env.action_spec())

print("\nOBSERVATION SPEC:")
print(env.observation_spec())

print("\nResetting simulation...")
timestep = env.reset()

print("Simulation reset successfully!")

print("\nInitial timestep:")
print(timestep)