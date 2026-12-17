from voter_form import pair,voter_request
lines=[(.1,.1,'First Name',85),(.1,.35,'Last Name',90),(.62,.06,'Alex',93),(.62,.3,'Lee',92),
       (.1,.60,"Relative's First Name",96),(.62,.55,'Robin',90)]
assert pair(lines)==('Alex','Lee')
assert not pair(lines+[(.62,.32,'Smith',91)])
assert not pair(lines[:2])
assert not pair(lines[:3]+lines[4:])
assert voter_request('what is name of voter?')
assert not voter_request("What is the voter's father's name?")
print('Field checks passed')
