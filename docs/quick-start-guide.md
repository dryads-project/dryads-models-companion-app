---
title: Dryads Companion App
subtitle: Quick Start Guide
scope: A step-by-step introduction to using the Dryads models in a web browser
organisation: Dryads project
version: 1.0
date: 26 November 2026
---

# About this guide

This guide shows, step by step and with pictures, how to use the Dryads
Companion App. The app lets you try the Dryads models from a web browser:

- **find fire, smoke or waste** in a photo or a video;
- **watch a live camera** and be shown when fire, smoke or waste appears;
- **see how a fire could spread** from a point on a map.

You do not need to install anything, and you do not need any technical
knowledge. You only need two things:

1. a computer with a web browser, such as Chrome, Firefox or Edge;
2. the address of the app, which the person who set it up will give you.

The pictures in this guide were taken from the app itself.

# 1. Opening the app

Type the address of the app into your browser and press Enter. The app opens
on the **Analyze** page.

![The app when it first opens](screenshots/01-analyze-start.jpg)

Figure 1 — The app when it first opens.
{: .caption }

The dark green bar at the top is always there. It has five pages:

| Page | What it is for |
|---|---|
| **Analyze** | Check a photo or a video |
| **Monitor** | Watch a live camera |
| **Simulate** | See how a fire could spread |
| **Models** | See which models are available |
| **Jobs** | Find things you did earlier |

At the right end of the bar, a green dot with the word **online** tells you
the app is working. If it says **offline**, wait a moment and reload the page.
If it stays offline, contact the person who set up the app.

# 2. Checking a photo or a video

Use the **Analyze** page to look for fire, smoke or waste in a file you
already have.

## 2.1 Choose the file and start

1. Click the box under **01 · Source** and pick your file, or drag the file
   onto the box. You can use one photo, one video, or a ZIP file of photos.
2. If you chose a video, you can decide how thoroughly to check it. "Analyze
   every 5th frame" means one picture in five is checked. A smaller number is
   more thorough and takes longer.
3. Under **02 · Model**, pick what to look for: fire and smoke, or waste.
4. Click **Run analysis**.

![A video has been chosen and the fire and smoke model selected](screenshots/02-analyze-ready.jpg)

Figure 2 — A video has been chosen and the model selected.
{: .caption }

## 2.2 Wait while it works

A bar shows how far the analysis has got. Underneath, a **live view** shows
the picture being checked at that moment, with a box drawn around anything
found. To stop early, click **Cancel**.

![The progress bar with the live view underneath](screenshots/03-analyze-progress.jpg)

Figure 3 — The analysis in progress, with the live view.
{: .caption }

## 2.3 Look at the results

When the analysis finishes, the results appear.

![The results: the picture with boxes, and the list of what was found](screenshots/04-analyze-results.jpg)

Figure 4 — The results of an analysis.
{: .caption }

- **The picture** shows a box around each thing found. The label gives what it
  is and a number between 0 and 1: how sure the model is. A value of 0.91
  means very sure; 0.36 means not very sure.
- **The list on the right** shows the same findings. Click one to highlight
  its box in the picture.
- **The slider under the picture** moves through a video, picture by picture.
  The ◀ and ▶ buttons, and the left and right arrow keys, do the same.

The bar above the picture lets you change what you see:

| Control | What it does |
|---|---|
| **Confidence** | Drag to the right to hide findings the model is less sure about. Drag to the left to see more. |
| **Classes** | Click a name, such as *smoke* or *fire*, to hide it. Click again to show it. |
| **Frames / Video** | For a video: switch between single pictures and the whole video. |
| **New analysis** | Start again with another file. |

## 2.4 Watch or save the video

If you analysed a video, click **Video** to play the whole video with the
boxes drawn in. To keep a copy, click **Video ↓**.

![The whole video playing, with boxes drawn in](screenshots/05-analyze-video.jpg)

Figure 5 — The analysed video, with boxes drawn in.
{: .caption }

The **Confidence** and **Classes** controls do not change this video. It
always shows the findings the model is reasonably sure about.
{: .note }

## 2.5 Save the findings as data

The buttons **COCO**, **YOLO**, **CSV** and **GEOJSON** save the list of
findings as a file, in four common formats. If you only want a simple table
that opens in a spreadsheet program, choose **CSV**. The file contains what is
on screen: if you hid some findings with the controls, they are left out.

# 3. Watching a live camera

Use the **Monitor** page to watch a camera and be shown when something
appears.

## 3.1 Start watching

1. Click **Monitor** in the top bar.
2. In the first box, type the address of the camera stream. It begins with
   `rtsp://`. The person in charge of the camera will give you this address.
3. If you like, give the camera a name in the second box, so that you can
   recognise it later.
4. Pick what to look for under **02 · Model**.
5. Click **Start monitoring**.

![The camera address, a name, and the model have been filled in](screenshots/06-monitor-start.jpg)

Figure 6 — Ready to start watching a camera.
{: .caption }

## 3.2 What you see

After a few seconds the live picture appears, with boxes around anything
found.

![The live picture with boxes, the state label, and the list of findings](screenshots/07-monitor-live.jpg)

Figure 7 — A camera being watched.
{: .caption }

The label at the top left tells you what is happening:

| Label | Meaning |
|---|---|
| **IDLE** | Nothing has been found. The app checks the picture now and then. |
| **SUSPECT** | Something may have been found. The app is now checking continuously. |
| **CONFIRMED** | It was found several times in a row. The app is recording. |

On the right you see what is being found at this moment, and below it a short
log of what has happened.

When a **CONFIRMED** period ends, a short recording of it appears under the
live picture. You can play it there.

## 3.3 Stop watching

| Button | What it does |
|---|---|
| **Detach** | Leaves the camera being watched and takes you back to the start. You can return to it from the **Jobs** page. |
| **Stop** | Stops watching and deletes the recordings. Save any recording you want to keep first. |

# 4. Seeing how a fire could spread

Use the **Simulate** page to see how a fire starting at a chosen point might
spread over the following hours.

## 4.1 Choose where and in what weather

1. Click **Simulate** in the top bar. A map appears.
2. Click the place on the map where the fire starts. A marker appears there.
   The place must be **inside the dashed outline**: this is the area the app
   has land information for.
3. On the right, fill in the weather:

    | Box | What to enter |
    |---|---|
    | **Temp °C** | The air temperature |
    | **Humidity %** | How humid the air is, from 0 to 100 |
    | **Wind km/h** | The wind speed |
    | **Wind from °** | Where the wind comes **from**: 0 is north, 90 is east, 180 is south, 270 is west |

4. Fill in how long to look ahead, in hours (**Duration h**), and how often to
   draw the fire's outline, in minutes (**Step min**).
5. Click **Run simulation**.

![The map with the fire's starting point marked, and the weather on the right](screenshots/08-simulate-setup.jpg)

Figure 8 — The starting point is marked and the weather is filled in.
{: .caption }

## 4.2 Wait while it works

A bar shows the progress and how long it has been running. A simulation
usually takes a minute or two. You can visit other pages and come back.

![The progress bar of a simulation](screenshots/09-simulate-progress.jpg)

Figure 9 — A simulation in progress.
{: .caption }

## 4.3 Look at the result

When it finishes, the map shows the burned area.

![The burned area on the map, coloured by time](screenshots/10-simulate-result.jpg)

Figure 10 — The result of a simulation.
{: .caption }

- **The colours show time.** Red is where the fire is first. Orange and yellow
  come next. Blue is the latest.
- **The timeline** at the top right lets you step through time. Drag the
  slider, or click ▶ to play it like a film. Underneath, the app shows how
  much time has passed and how large the burned area is.
- **The list below the timeline** lets you save the burned area at each moment
  as a map file, for people who work with mapping software.
- **New simulation** starts again.

Out of the box, the app uses made-up example land inside the dashed outline,
not the real land at that place. With the example land, the result shows how
the app works but says nothing about a real location. For real results, the
person who set up the app must first load real land information for your area.
{: .note }

# 5. Seeing which models are available

Click **Models** in the top bar. Each card describes one model: its name, what
it looks for, and the things it can tell apart.

![The Models page, with one card for each model](screenshots/11-models.jpg)

Figure 11 — The Models page.
{: .caption }

If a model you expect is missing, tell the person who set up the app. A
message at the top of this page explains what is wrong.

# 6. Finding things you did earlier

Click **Jobs** in the top bar. The page lists everything that has been done:
every analysis, every camera watched, every simulation. The newest is at the
top.

![The Jobs page, listing earlier work](screenshots/12-jobs.jpg)

Figure 12 — The Jobs page.
{: .caption }

| Button | What it does |
|---|---|
| **Open** | Shows that piece of work again |
| **Delete** | Removes it for good, together with its pictures and recordings. The app asks you to confirm. |

The **Status** column tells you whether a piece of work is still running, has
completed, or has failed. The buttons at the top right show only the running,
completed or failed ones.

# 7. If something does not work

| What you see | What to do |
|---|---|
| The dot at the top right says **offline** | Wait a moment and reload the page. If it stays offline, contact the person who set up the app. |
| "No detection models registered" | No model is available yet. Contact the person who set up the app. |
| Nothing is found in your photo or video | Drag the **Confidence** slider to the left to see findings the model is less sure about. |
| Too many wrong findings | Drag the **Confidence** slider to the right. |
| The camera picture never appears | Check the camera address for typing mistakes. If it is correct, the app may not be able to reach the camera; ask the person in charge of the camera. |
| The map does not accept your click | The point is outside the dashed outline. Click inside it. |
| Something stays "running" and nothing happens | Open the **Jobs** page, delete it, and start it again. |
