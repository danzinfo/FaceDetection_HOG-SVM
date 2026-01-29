#Face Detection - using Haarcascade Algorithm
#It detects only the faces

import cv2
import numpy as np
import dlib

cam=cv2.VideoCapture(0)

ret,frame=cam.read()

#Load HOG + SVM face detection from dlib
hog_face_detector=dlib.get_frontal_face_detector()


#webcam loop
while True:
    ret,frame=cam.read()
    if not ret:
        break

    #preprocessing - Convert to grayscale
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

    
    #Detect faces
    faces=hog_face_detector(gray)

    #Draw rectangle
    for face in faces:
        x,y,w,h=face.left(),face.top(),face.width(),face.height()
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

        
    #Show output
    cv2.imshow('Webcam',frame)

    #Exit on 'q' key press
    if cv2.waitKey(1) & 0XFF==ord('q'):
         break

    
cam.release()
cv2.destroyAllWindows()

