
from controller import Robot

# Initialize Webots robot
robot = Robot()
timestep = int(robot.getBasicTimeStep())

print("================================")
print("HUMAN EXERCISE COMPANION DRONE")
print("GPS-INDEPENDENT SENSOR TEST")
print("================================")

# Initialize camera
camera = robot.getDevice("camera")
camera.enable(timestep)

# Initialize IMU
imu = robot.getDevice("inertial unit")
imu.enable(timestep)

# Initialize gyroscope
gyro = robot.getDevice("gyro")
gyro.enable(timestep)

# Initialize downward distance sensor
altitude_sensor = robot.getDevice("altitude_sensor")
altitude_sensor.enable(timestep)

# Initialize four propeller motors
motor_names = [
    "front left propeller",
    "front right propeller",
    "rear left propeller",
    "rear right propeller"
]

motors = []

for name in motor_names:
    motor = robot.getDevice(name)
    motor.setPosition(float("inf"))
    motor.setVelocity(0.0)
    motors.append(motor)

print("All drone devices initialized.")

# Sensor testing loop
while robot.step(timestep) != -1:

    image = camera.getImage()
    orientation = imu.getRollPitchYaw()
    angular_velocity = gyro.getValues()
    distance = altitude_sensor.getValue()

    print("Altitude sensor:", distance)
    print("IMU:", orientation)
    print("Gyroscope:", angular_velocity)


