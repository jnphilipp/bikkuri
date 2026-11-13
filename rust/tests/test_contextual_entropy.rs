// Copyright (C) 2026 J. Nathanael Philipp (jnphilipp) <jnathanael@philipp.land>
//
// Bikkuri, calculate the surprisal of words in texts.
//
// This file is part of bikkuri.
//
// bikkuri is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// bikkuri is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with bikkuri. If not, see <http://www.gnu.org/licenses/>
//
// SPDX-License-Identifier: GPL-3.0-or-later

extern crate bikkuri;

use bikkuri::contextual_entropy;
use std::error;

#[test]
fn test_contextual_entropy() -> Result<(), Box<dyn error::Error>> {
    let values = contextual_entropy(
        &vec![
            vec!["lorem", "ipsum", "doloret", "sit", "amet"],
            vec!["sit", "amet", "lorem"],
            vec!["lorem", "doloret", "amet"],
            vec!["ipsum", "sit", "amet"],
            vec!["doloret", "sit", "amet"],
            vec!["lorem", "ipsum", "doloret", "sit", "amet"],
        ],
        2,
    )?;
    assert_eq!(*values.get("lorem").unwrap(), 0.8112781244591328);
    assert_eq!(*values.get("ipsum").unwrap(), 0.9182958340544896);
    assert_eq!(*values.get("doloret").unwrap(), 1.5);
    assert_eq!(*values.get("sit").unwrap(), 1.3709505944546687);
    assert_eq!(*values.get("amet").unwrap(), 0.6500224216483541);

    Ok(())
}
