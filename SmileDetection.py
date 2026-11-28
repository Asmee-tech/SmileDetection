import cv2
import os
datassets="Data_Assets"
haar_face_file="opencv-assets-main/haarcascade_frontalface_default.xml"
haar_smile_file="opencv-assets-main/haarcascade_smile.xml"
face_classifier=cv2.CascadeClassifier(haar_face_file)
smile_classifier=cv2.CascadeClassifier(haar_smile_file)
video=cv2.VideoCapture(0)
while video.isOpened():
    return_val,img=video.read()
    gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces=face_classifier.detectMultiScale(gray,1.2,4)
    # print(faces)
    for (x,y,w,h)in faces:
        cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)
        face=gray[y:y+h,x:x+w]
        smiles=smile_classifier.detectMultiScale(face,1.8,20)
        # print(smiles)
        if len(smiles)>0:
            cv2.putText(img,"Smiling",(x,y-10),cv2.FONT_HERSHEY_TRIPLEX,1,(200,252,56),1)
        else:
            cv2.putText(img,"Not Smiling",(x,y-10),cv2.FONT_HERSHEY_TRIPLEX,1,(200,252,56),1)
        face_resize=cv2.resize(face,(130,130))
    cv2.imshow("Face",img)
    key=cv2.waitKey(10)
    if key==27:
        break