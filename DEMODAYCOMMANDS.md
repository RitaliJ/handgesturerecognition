# DEMO DAY COMMANDS FOR DEMO!

Connect op amp to -5V power supply.
Connect ground of power supply to ground of Arduino.
Connect Arduino into the board.

In the terminal, navigate into the ee45-project/nmosdesigncode directory.
Run the following command
```
python inference_host.py --port /dev/tty.usbmodem1101 --model gesture_net.pt --show
```
or the following command if the model has been moved into a subdirectory.
```
python inference_host.py --port /dev/tty.usbmodem1101 --model model1/gesture_net.pt --show
```

# DEBUGGING/PREPARATION STEPS

If the port is not working, run the ls /dev/tty.usb* command to find the correct Arduino port. Make sure that the correct sketch is uploaded to the arduino and that send frames option is set to true inside the arduino code.

TRAINING:
run 
```
python train_gesture_model.py
```
or look inside the file for more options

DATA COLLECTION:
python heatmap_host.py --port /dev/tty.usbmodem1101 --save nonegesture.npz --label none