//! Public Lua variable discovery for the Inspector.
//!
//! Scripts declare values in a `public` table:
//!
//! ```lua
//! public = {
//!     speed = 5.0,
//!     label = "Player",
//!     active = true,
//!     target = { type = "GameObject" },
//!     body = { type = "Rigidbody" },
//! }
//! ```
//!
//! The parser intentionally understands only this small declaration subset; it
//! never executes a script while the editor is merely inspecting it.

use std::collections::BTreeMap;
use std::fs;

use nuts_core::LuaScriptValue;

/// Type of one public variable shown in the Lua Script Inspector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PublicVariableKind {
    Bool,
    Integer,
    Number,
    String,
    GameObject,
    Component(String),
}

impl PublicVariableKind {
    pub fn label(&self) -> String {
        match self {
            Self::Bool => "bool".to_owned(),
            Self::Integer => "int".to_owned(),
            Self::Number => "float".to_owned(),
            Self::String => "string".to_owned(),
            Self::GameObject => "GameObject".to_owned(),
            Self::Component(name) => name.clone(),
        }
    }
}

/// One public variable and the default value written in the script.
#[derive(Debug, Clone, PartialEq)]
pub struct PublicVariable {
    pub name: String,
    pub kind: PublicVariableKind,
    pub default: LuaScriptValue,
}

/// Parse `public` declarations from Lua source.
pub fn parse_public_variables(source: &str) -> Vec<PublicVariable> {
    let tokens = lex(source);
    let mut variables = Vec::new();
    let mut index = 0;
    while index < tokens.len() {
        if !matches!(&tokens[index], Token::Ident(name) if name == "public") {
            index += 1;
            continue;
        }
        index += 1;
        if matches!(tokens.get(index), Some(Token::Eq)) {
            index += 1;
            if matches!(tokens.get(index), Some(Token::LBrace)) {
                if let Some(ParsedValue::Table(entries)) = parse_value(&tokens, &mut index) {
                    for (name, value) in entries {
                        if let Some(variable) = variable_from_value(name, value) {
                            insert_variable(&mut variables, variable);
                        }
                    }
                }
            }
            continue;
        }
        if matches!(tokens.get(index), Some(Token::Dot)) {
            index += 1;
            let Some(Token::Ident(name)) = tokens.get(index).cloned() else {
                continue;
            };
            index += 1;
            if !matches!(tokens.get(index), Some(Token::Eq)) {
                continue;
            }
            index += 1;
            if let Some(value) = parse_value(&tokens, &mut index) {
                if let Some(variable) = variable_from_value(name, value) {
                    insert_variable(&mut variables, variable);
                }
            }
        }
    }
    variables
}

/// Read and parse a script file for the Inspector.
pub fn discover_public_variables(path: &str) -> Result<Vec<PublicVariable>, String> {
    let source = fs::read_to_string(path)
        .map_err(|error| format!("Could not read Lua script {path}: {error}"))?;
    Ok(parse_public_variables(&source))
}

fn insert_variable(variables: &mut Vec<PublicVariable>, variable: PublicVariable) {
    if let Some(existing) = variables
        .iter_mut()
        .find(|existing| existing.name == variable.name)
    {
        *existing = variable;
    } else {
        variables.push(variable);
    }
}

fn variable_from_value(name: String, value: ParsedValue) -> Option<PublicVariable> {
    let (kind, default) = match value {
        ParsedValue::Bool(value) => (PublicVariableKind::Bool, LuaScriptValue::Bool(value)),
        ParsedValue::Integer(value) => {
            (PublicVariableKind::Integer, LuaScriptValue::Integer(value))
        }
        ParsedValue::Number(value) => (PublicVariableKind::Number, LuaScriptValue::Number(value)),
        ParsedValue::String(value) => (PublicVariableKind::String, LuaScriptValue::String(value)),
        ParsedValue::Table(entries) => {
            let type_name = entries.iter().find_map(|(key, value)| {
                if key == "type" {
                    if let ParsedValue::String(value) = value {
                        return Some(value.clone());
                    }
                }
                None
            })?;
            let normalized = type_name.trim().to_ascii_lowercase();
            if normalized == "gameobject" || normalized == "game object" {
                (
                    PublicVariableKind::GameObject,
                    LuaScriptValue::GameObject(None),
                )
            } else {
                (
                    PublicVariableKind::Component(type_name.clone()),
                    LuaScriptValue::Component {
                        entity: None,
                        component: type_name,
                    },
                )
            }
        }
        ParsedValue::Nil | ParsedValue::Other => return None,
    };
    Some(PublicVariable {
        name,
        kind,
        default,
    })
}

#[derive(Debug, Clone, PartialEq)]
enum ParsedValue {
    Bool(bool),
    Integer(i64),
    Number(f64),
    String(String),
    Nil,
    Table(Vec<(String, ParsedValue)>),
    Other,
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Ident(String),
    String(String),
    Number(String),
    True,
    False,
    Nil,
    LBrace,
    RBrace,
    Eq,
    Comma,
    Dot,
    Other,
}

fn lex(source: &str) -> Vec<Token> {
    let chars: Vec<char> = source.chars().collect();
    let mut tokens = Vec::new();
    let mut index = 0;
    while index < chars.len() {
        let character = chars[index];
        if character.is_whitespace() {
            index += 1;
            continue;
        }
        if character == '-' && chars.get(index + 1) == Some(&'-') {
            index += 2;
            if chars.get(index) == Some(&'[') && chars.get(index + 1) == Some(&'[') {
                index += 2;
                while index + 1 < chars.len() {
                    if chars[index] == ']' && chars[index + 1] == ']' {
                        index += 2;
                        break;
                    }
                    index += 1;
                }
            } else {
                while index < chars.len() && chars[index] != '\n' {
                    index += 1;
                }
            }
            continue;
        }
        if character == '"' || character == '\'' {
            let quote = character;
            index += 1;
            let mut value = String::new();
            while index < chars.len() {
                let character = chars[index];
                index += 1;
                if character == quote {
                    break;
                }
                if character == '\\' {
                    match chars.get(index).copied() {
                        Some('n') => {
                            value.push('\n');
                            index += 1;
                        }
                        Some('r') => {
                            value.push('\r');
                            index += 1;
                        }
                        Some('t') => {
                            value.push('\t');
                            index += 1;
                        }
                        Some(escaped) => {
                            value.push(escaped);
                            index += 1;
                        }
                        None => {}
                    }
                } else {
                    value.push(character);
                }
            }
            tokens.push(Token::String(value));
            continue;
        }
        if character.is_ascii_digit()
            || (character == '-'
                && chars
                    .get(index + 1)
                    .is_some_and(|next| next.is_ascii_digit()))
        {
            let start = index;
            index += 1;
            while index < chars.len()
                && (chars[index].is_ascii_digit()
                    || matches!(chars[index], '.' | 'e' | 'E' | '+' | '-'))
            {
                index += 1;
            }
            tokens.push(Token::Number(chars[start..index].iter().collect()));
            continue;
        }
        if character.is_alphabetic() || character == '_' {
            let start = index;
            index += 1;
            while index < chars.len() && (chars[index].is_alphanumeric() || chars[index] == '_') {
                index += 1;
            }
            let word: String = chars[start..index].iter().collect();
            tokens.push(match word.as_str() {
                "true" => Token::True,
                "false" => Token::False,
                "nil" => Token::Nil,
                _ => Token::Ident(word),
            });
            continue;
        }
        tokens.push(match character {
            '{' => Token::LBrace,
            '}' => Token::RBrace,
            '=' => Token::Eq,
            ',' => Token::Comma,
            '.' => Token::Dot,
            _ => Token::Other,
        });
        index += 1;
    }
    tokens
}

fn parse_value(tokens: &[Token], index: &mut usize) -> Option<ParsedValue> {
    let token = tokens.get(*index)?.clone();
    *index += 1;
    match token {
        Token::True => Some(ParsedValue::Bool(true)),
        Token::False => Some(ParsedValue::Bool(false)),
        Token::Nil => Some(ParsedValue::Nil),
        Token::String(value) => Some(ParsedValue::String(value)),
        Token::Number(value) => {
            if !value.contains(['.', 'e', 'E']) {
                if let Ok(integer) = value.parse::<i64>() {
                    return Some(ParsedValue::Integer(integer));
                }
            }
            value.parse::<f64>().ok().map(ParsedValue::Number)
        }
        Token::LBrace => {
            let mut entries = Vec::new();
            while *index < tokens.len() {
                if matches!(tokens.get(*index), Some(Token::RBrace)) {
                    *index += 1;
                    break;
                }
                let key = match tokens.get(*index)?.clone() {
                    Token::Ident(key) | Token::String(key) => key,
                    Token::RBrace => break,
                    _ => {
                        *index += 1;
                        continue;
                    }
                };
                *index += 1;
                if !matches!(tokens.get(*index), Some(Token::Eq)) {
                    continue;
                }
                *index += 1;
                if let Some(value) = parse_value(tokens, index) {
                    entries.push((key, value));
                }
                if matches!(tokens.get(*index), Some(Token::Comma)) {
                    *index += 1;
                }
            }
            Some(ParsedValue::Table(entries))
        }
        _ => Some(ParsedValue::Other),
    }
}

/// Convert a public-variable default into the map keyed by variable name.
pub fn defaults_for(variables: &[PublicVariable]) -> BTreeMap<String, LuaScriptValue> {
    variables
        .iter()
        .map(|variable| (variable.name.clone(), variable.default.clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_public_scalars_and_component_types() {
        let source = r#"
            local hidden = 3
            public = {
                speed = 5.0,
                count = 4,
                label = "Player",
                enabled = true,
                target = { type = "GameObject" },
                body = { type = "Rigidbody" },
            }

            public.extra = false
        "#;
        let variables = parse_public_variables(source);
        assert_eq!(variables.len(), 7);
        assert_eq!(variables[0].name, "speed");
        assert_eq!(variables[0].kind, PublicVariableKind::Number);
        assert_eq!(variables[0].default, LuaScriptValue::Number(5.0));
        assert_eq!(variables[1].kind, PublicVariableKind::Integer);
        assert_eq!(
            variables[2].default,
            LuaScriptValue::String("Player".to_owned())
        );
        assert_eq!(variables[3].kind, PublicVariableKind::Bool);
        assert_eq!(variables[4].kind, PublicVariableKind::GameObject);
        assert_eq!(
            variables[5].kind,
            PublicVariableKind::Component("Rigidbody".to_owned())
        );
        assert_eq!(variables[6].name, "extra");
        assert_eq!(variables[6].default, LuaScriptValue::Bool(false));
    }

    #[test]
    fn ignores_comments_and_untyped_values() {
        let source = r#"
            -- public.fake = "comment"
            public = {
                real = "value", -- public.other = 3
                unknown = nil,
            }
        "#;
        let variables = parse_public_variables(source);
        assert_eq!(variables.len(), 1);
        assert_eq!(variables[0].name, "real");
    }
}
