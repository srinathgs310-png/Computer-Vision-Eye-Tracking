# Computer-Vision-Eye-Tracking
A python program for pupil and iris measurement and 2D eye-movement analysis. This project is mainly focused to visually observe the changes in the pupil and iris 
under different lighting conditions.

DATA SET CRIDITS:-
  This project uses publicly available research datasets. We sincerely acknowledge the researchers and institutions.
  1. PopEYE_2022_images
  2. APURE - pupil response with video

LIBRARYS REQUIRED FOR THE PROJECT:-
  1. CS2
  2. CSV
  3. numpy
  4. matplotlib.pyplot
  5. sys
  6. pandas

LABEL_PUPILS.PY:
   In the main project the avarage of minimum and maximum diameters(in pixels) of the pupil and iris under the different lighting conditions is manually measured 
by using (label_pupils.py) program from the PopEye_2022_images dataset, which creates a CSV file label.csv storing the diameters(in pixels) for each eye. 

PUPIL_TRACKER.PY:
  The pupil_tracker is the main project which Detects and tracks pupil and iris boundaries in eye images using OpenCV. Extracts measurements such as pupil diameter,
iris diameter, pupil-iris ratio and 2D eye-movement analysis.

  For analysis, a video in Infrared(IR) Camera should be recorde, which is best and easy for the detection of pupil inside iris. The video should only be recorded
in an Infrared(IR) Camera in MP4 formate, The recorded video path should be pasted in the 9th line of code inside the double quotes. Three window of which one is 
the actual video in which the pupil is detected with green circle and iris with blue ellipse, The other two windows are the visuall graphs of pupil diameter,  
pupil - iris ratio and eye - movement detection in respective angles. The recommended distance to record the subject's eye is between 5 to 10 centimeters away
from the subject's eye. In my case i didn't possess a Infrared(IR) Camera so i used the APURE - pupil response with time dataset which is a real time video of
twenty individual's(10 male and 10 female) eye. The videos are provided for both pair of eyes in a controled environment.

  AI models used for research and testing: ChatGPT - ASTRA 6.2 and Claude Opus 5.5

  The results may be not exactly accurate and may give some inaccurate results depending on the video quality and environmetal conditions. Any currepted video or 
any other issues in the video may give inaccurate results
