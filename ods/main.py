import cv2
from ultralytics import YOLO

'''
Settings
1 = SSD MobileNet V3
2 = YOLO
'''
model_choice = 2

'''
Confidence threshold
Threshold to detect object
'''
thres = 0.5

'''
Start Webcam
'''
cap = cv2.VideoCapture(0) # Start video capture using your default camera

cap.set(3,648) # 3 represents the width=648px
cap.set(4,448) # 4 represents the height=448px
cap.set(10,70) # 10 represents the brightness=70%

'''
Load COCO class names
Used by the original SSD MobileNet model
'''
className = [] # Empty list
classFile = 'coco.names'

with open(classFile, 'rt') as f:
	className = f.read().rstrip('\n').split('\n')

'''
Load SSD MobileNet model
'''
configPath = "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt" # It contains the features.
weightPath = "frozen_inference_graph.pb" # It contains the model.

if model_choice == 1:
	net = cv2.dnn_DetectionModel(weightPath,configPath)

	net.setInputSize(320,320) # Resize image to 320x320 pixels

	net.setInputScale(1.0/127.5) # Normalize pixel values to [-1,1]

	net.setInputMean((127.5,127.5,127.5)) # Mean subtraction, subtract 127.5 from each channel.

	net.setInputSwapRB(True) # Swap channels from BGR to RGB.

elif model_choice == 2:
	model = YOLO("yolo11n.pt")

'''
Main Loop
'''
while True:
	success, img = cap.read()

	if not success:
		print("Unable to read from the webcam.")
		break
	
	
	if model_choice == 1:				#SSD MobileNet detection
		classIds, confs, bbox = net.detect(img, confThreshold = thres)
	
		if len(classIds) != 0:
			for classId, confidence, box in zip(classIds.flatten(), confs.flatten(), bbox):
				cv2.rectangle(img, box, color=(0,255,0), thickness=2)	#Draw bounding box
				cv2.putText(img, className[classId-1].upper(), (box[0]+10,box[1]+30), cv2.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 2)
	
	elif model_choice == 2:				#YOLO detection
		results = model.predict(img, conf = thres, verbose = False)
		result = results[0]
		boxes = result.boxes
		for box in boxes:
			x1, y1, x2, y2 = map(int, box.xyxy[0])	#Get bounding box coordinates
			confidence = float(box.conf[0])	#Get confidence
			classId = int(box.cls[0])	#Get class ID
			label = result.names[classId]	#Get class name
			cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)	#Draw bounding box
			text = f"{label.upper()} {confidence:.2f}"	#Display class name + confidence
			cv2.putText(img, text, (x1, y1 - 10), cv2.FONT_HERSHEY_COMPLEX, 0.7, (0, 255, 0), 2)

	'''
	Display output
	'''
	cv2.imshow("Object Detection", img)
	if cv2.waitKey(1) & 0xFF==ord('q'):	#Press q to exit
		break

'''
Release resources
'''
cap.release()
cv2.destroyAllWindows()