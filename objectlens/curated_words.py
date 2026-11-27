"""Hand-written list of things people actually hold up to a camera, plus 'distractor' words
(hand, finger, face...) so a close-up of a hand is called a hand instead of a random object."""

CURATED = """
wallet, leather wallet, purse, coin purse, card holder, credit card, id card, passport, banknote, coin, key, house key, key chain,
car key fob, computer mouse, wireless mouse, trackpad, keyboard, laptop, laptop charger, phone charger, charging cable, usb cable,
usb flash drive, power bank, earbuds, airpods case, headphones, smartphone, iphone, tablet, ipad, smartwatch, wristwatch, calculator,
television remote control, game controller, joystick, webcam, microphone, speaker, router, hard drive, sd card, battery, light bulb,
flashlight, extension cord, power strip, wall outlet, plug adapter, pen, ballpoint pen, pencil, marker, highlighter, eraser,
pencil sharpener, ruler, stapler, staple remover, paper clip, binder clip, tape dispenser, glue stick, scissors, notebook, spiral notebook,
textbook, sticky notes, index card, folder, envelope, sheet of paper, printed page, calendar, planner, sketchbook, water bottle,
reusable water bottle, thermos, coffee mug, tea cup, drinking glass, soda can, plastic cup, paper cup, plate, bowl, spoon, fork, knife,
chopsticks, straw, lunch box, snack bag, chips bag, candy, chocolate bar, gum, granola bar, apple, banana, orange, lemon, pear,
grapes, strawberry, bread, cookie, sandwich, pizza slice, egg, cereal box, milk carton, juice box, medicine bottle, pill bottle,
vitamin bottle, bandage, thermometer, face mask, hand sanitizer, lotion bottle, soap bar, toothbrush, toothpaste, comb, hairbrush,
hair tie, razor, deodorant, perfume bottle, lip balm, lipstick, makeup brush, nail polish, tissue box, tissue, towel, sunglasses,
eyeglasses, contact lens case, hat, baseball cap, beanie, scarf, glove, sock, shoe, sneaker, sandal, belt, tie, bracelet, necklace,
ring, earring, backpack, tote bag, handbag, suitcase, umbrella, pillow, blanket, stuffed animal, teddy bear, toy car, action figure,
lego brick, rubik's cube, dice, playing cards, chess piece, board game, puzzle piece, ball, basketball, soccer ball, tennis ball,
football, frisbee, yo-yo, guitar, ukulele, violin, harmonica, drumstick, book, hardcover book, paperback book, magazine, newspaper,
bible, dictionary, sticker, poster, photograph, picture frame, painting, mirror, clock, alarm clock, vase, flower, plant, potted plant,
candle, lamp, desk lamp, fan, remote, screwdriver, hammer, wrench, pliers, tape measure, drill, nail, screw, scissors, utility knife,
duct tape, rope, zip tie, batteries, padlock, lock, doorknob, hanger, clothes pin, iron, hair dryer, curling iron, vacuum cleaner,
broom, mop, bucket, trash can, plastic bag, paper bag, cardboard box, shoe box, gift box, wrapping paper, balloon, ribbon, toy,
coaster, tray, cutting board, spatula, whisk, can opener, bottle opener, kettle, toaster, blender, cooking pot, frying pan, jar,
glass jar, bottle, wine bottle, beer bottle, can, tin can, cup, mug, hand, human hand, fist, finger, thumb, palm, arm, face, human face,
head, hair, ear, nose, eye, mouth, shirt, hoodie, sweater, jacket, jeans, wall, ceiling, floor, table, desk, chair, couch, bed,
bedsheet, curtain, door, window, shelf, bookshelf, screen, monitor, television, projector, camera, digital camera, camcorder, tripod, drone
"""

COCO_FIXES = {"mouse": "computer mouse", "remote": "television remote control", "tv": "television", "couch": "sofa"}
